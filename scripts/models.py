"""Streamed calls to reader models through each provider's official SDK: anthropic, openai and google-genai.

Each SDK stream is read back as the event dicts the provider documents, so one reader per protocol turns the
events into a Reply. Streaming keeps relay gateways from closing a request that sends no bytes for a couple of
minutes, which a long-thinking model does when not streamed. Gemini runs as a background interaction: Google
carries the generation on past its per-request limits, and a stream cut on the way is read again from Google.
"""
import base64
import functools
import inspect
import json
import mimetypes
import re
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import anthropic
import httpx2
import openai
from google import genai
from google.auth.exceptions import RefreshError
from google.genai import types as genai_types
from google.genai._interactions import GeminiNextGenAPIClientError
from google.oauth2.credentials import Credentials

from endpoints import Entry, WireProtocol


@dataclass(frozen=True, slots=True)
class Media:
    """A file the model reads as it is, sent inline with the MIME type its extension gives."""
    path: str
    mime: str

    @classmethod
    def of(cls, path: str | Path) -> Media:
        mime = mimetypes.guess_type(path)[0]
        if not mime:
            raise ValueError(f"无法从扩展名判断 {path} 的文件类型")
        return cls(str(path), mime)


type Event = dict[str, Any]
type Usage = dict[str, Any]
type Body = dict[str, Any]
type Piece = str | Media
type Segment = tuple[Piece, bool]
type StreamReader = Callable[[Iterable[Event]], Reply]

RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504, 529})
CLOUD_PLATFORM = "https://www.googleapis.com/auth/cloud-platform"
# The largest max_output_tokens Google accepts for Gemini 4.
GEMINI_MAX_OUTPUT = 1_048_576
# A Google base URL: the host and API version, and for Agent Platform the project and location.
GOOGLE_BASE = re.compile(r"(?P<host>https?://[^/]+)/(?P<version>v[^/]+)(?:/projects/(?P<project>[^/]+)/locations/(?P<location>[^/]+))?/?")


class Retryable(Exception):
    """The exchange failed in a way the same request can get past: the connection, a gateway, a cut stream."""


class Truncated(RuntimeError):
    """The model stopped at the output limit, most often with its thinking; the same request tends to stop there again."""

    def __init__(self, detail: str) -> None:
        super().__init__(f"回答在输出上限处中断（{detail}），没有得到完整的回答。思考用掉了大部分输出时，用 --effort 调低推理强度后重发。")


@dataclass(frozen=True, slots=True)
class Citation:
    """A source the model cited; end is the character offset into Reply.text where the cited passage ends."""
    end: int
    url: str
    title: str


@dataclass(frozen=True, slots=True)
class Reply:
    text: str
    usage: Usage
    refusal: str | None = None
    interaction_id: str | None = None
    searches: int = 0
    citations: tuple[Citation, ...] = ()


class _Parts:
    """Answer text that arrives as separately indexed parts; each citation is placed within its own part, by a
    character or UTF-8 byte offset, or at the part's end when it has none."""

    def __init__(self, utf8_offsets: bool = False, sep: str = "") -> None:
        self.utf8_offsets = utf8_offsets
        self.sep = sep
        self.pieces: dict[object, list[str]] = {}
        self.marks: dict[object, list[tuple[int | None, str, str]]] = {}

    def add(self, key: object, piece: str) -> None:
        self.pieces.setdefault(key, []).append(piece)

    def cite(self, key: object, note: dict[str, Any], end: object = None) -> None:
        if isinstance(url := note.get("url"), str):
            self.pieces.setdefault(key, [])
            self.marks.setdefault(key, []).append((end if isinstance(end, int) else None, url, str(note.get("title") or url)))

    def _local(self, part: str, end: int | None) -> int:
        if end is None:
            return len(part)
        if self.utf8_offsets:
            return len(part.encode()[:end].decode(errors="ignore"))
        return min(end, len(part))

    def assemble(self) -> tuple[str, tuple[Citation, ...]]:
        text = ""
        citations: list[Citation] = []
        for key, pieces in self.pieces.items():
            part = "".join(pieces)
            if text and part:
                text += self.sep
            citations += [Citation(len(text) + self._local(part, end), url, title) for end, url, title in self.marks.get(key, [])]
            text += part
        return text, tuple(citations)


def _failed(error: object) -> Retryable:
    return Retryable(json.dumps(error, ensure_ascii=False))


def _read_responses(events: Iterable[Event]) -> Reply:
    # With web search the answer may come as several message items, a short one before the searches.
    parts = _Parts(sep="\n\n")
    searches = 0
    for ev in events:
        part = (ev.get("output_index"), ev.get("content_index"))
        match ev:
            case {"type": "response.output_text.delta", "delta": str(piece)}:
                parts.add(part, piece)
            case {"type": "response.output_text.annotation.added", "annotation": {"type": "url_citation", **note}}:
                parts.cite(part, note, note.get("end_index"))
            case {"type": "response.output_item.added", "item": {"type": "web_search_call"}}:
                searches += 1
            case {"type": "response.incomplete", "response": response}:
                raise Truncated(json.dumps(response.get("incomplete_details") or {}, ensure_ascii=False))
            case {"type": "response.completed", "response": response}:
                text, citations = parts.assemble()
                return Reply(text, response.get("usage") or {}, searches=searches, citations=citations)
            case {"type": "response.failed", "response": response}:
                raise _failed(response.get("error"))
            case {"type": "error"}:
                raise _failed(ev)
            case _:
                pass
    raise Retryable("stream ended before response.completed")


def _read_interactions(events: Iterable[Event]) -> Reply:
    # Google gives a citation's end as a UTF-8 byte offset into the text of its step.
    parts = _Parts(utf8_offsets=True)
    interaction_id: str | None = None
    searches = 0
    for ev in events:
        match ev:
            case {"event_type": "interaction.created", "interaction": {"id": str(created)}}:
                interaction_id = created
            case {"event_type": "step.start", "step": {"type": "google_search_call"}}:
                searches += 1
            case {"event_type": "step.delta", "delta": {"type": "text", "text": str(piece)}}:
                parts.add(ev.get("index"), piece)
            case {"event_type": "step.delta", "delta": {"type": "text_annotation_delta", **fields}}:
                if isinstance(piece := fields.get("text"), str):
                    parts.add(ev.get("index"), piece)
                notes: list[dict[str, Any]] = fields.get("annotations") or []
                for note in notes:
                    if note.get("type") == "url_citation":
                        parts.cite(ev.get("index"), note, note.get("end_index"))
            case {"event_type": "interaction.completed", "interaction": {"status": "failed" | "cancelled" as status}}:
                raise Retryable(f"interaction {status}")
            case {"event_type": "interaction.completed", "interaction": {"status": "incomplete"}}:
                raise Truncated("interaction incomplete")
            case {"event_type": "interaction.completed", "interaction": {"status": "completed"} as interaction}:
                text, citations = parts.assemble()
                return Reply(text, interaction.get("usage") or {}, interaction_id=interaction.get("id", interaction_id), searches=searches, citations=citations)
            case {"event_type": "error"} | {"error": _}:
                raise _failed(ev.get("error", ev))
            case _:
                pass
    raise Retryable("stream ended before interaction.completed")


def _read_anthropic(events: Iterable[Event]) -> Reply:
    # A cited passage is a text block of its own, so each citation goes at the end of its block.
    parts = _Parts()
    searches = 0
    usage: Usage = {}
    stop: str | None = None
    details: dict[str, Any] | None = None
    for ev in events:
        match ev:
            case {"type": "content_block_delta", "delta": {"type": "text_delta", "text": str(piece)}}:
                parts.add(ev.get("index"), piece)
            case {"type": "content_block_delta", "delta": {"type": "citations_delta", "citation": citation}}:
                parts.cite(ev.get("index"), cast(dict[str, Any], citation))
            case {"type": "content_block_start", "content_block": {"type": "server_tool_use", "name": "web_search"}}:
                searches += 1
            case {"type": "message_start", "message": message}:
                usage |= message.get("usage") or {}
            case {"type": "message_delta", "delta": delta}:
                usage |= ev.get("usage") or {}
                stop = delta.get("stop_reason") or stop
                details = delta.get("stop_details") or ev.get("stop_details") or details
            case {"type": "message_stop"} if stop == "max_tokens":
                raise Truncated("stop_reason max_tokens")
            case {"type": "message_stop"}:
                refusal = ((details or {}).get("category") or "unnamed") if stop == "refusal" else None
                text, citations = parts.assemble()
                return Reply(text, usage, refusal, searches=searches, citations=citations)
            case {"type": "error"}:
                raise _failed(ev.get("error", ev))
            case _:
                pass
    raise Retryable("stream ended before message_stop")


READERS: dict[str, StreamReader] = {"openai-responses": _read_responses, "gemini-interactions": _read_interactions, "anthropic": _read_anthropic}


def _http(proxy: str, timeout: float) -> httpx2.Client:
    # The reader's own proxy setting decides; the environment's proxy variables are not read.
    return httpx2.Client(proxy=proxy or None, trust_env=False, timeout=timeout)


@functools.cache
def _client(protocol: str, base_url: str, key: str, credentials_file: str, proxy: str, timeout: float) -> Any:
    match protocol:
        case "anthropic":
            # The config names the versioned REST base, as relays document it; the SDK adds /v1 itself.
            return anthropic.Anthropic(api_key=key, base_url=base_url.rstrip("/").removesuffix("/v1"), max_retries=0, http_client=_http(proxy, timeout))
        case "openai-responses":
            return openai.OpenAI(api_key=key, base_url=base_url, max_retries=0, http_client=_http(proxy, timeout))
        case _:
            if not (base := GOOGLE_BASE.fullmatch(base_url)):
                raise RuntimeError(f"无法识别的 Google 接口地址：{base_url}")
            # attempts counts the first request: 1 turns off the retries the Interactions client makes by default.
            options = genai_types.HttpOptions(api_version=base["version"], timeout=int(timeout * 1000), client_args={"proxy": proxy or None, "trust_env": False},
                                              retry_options=genai_types.HttpRetryOptions(attempts=1))
            if base["project"]:
                # google-auth leaves the parameters of this classmethod unannotated.
                credentials = Credentials.from_authorized_user_file(credentials_file, [CLOUD_PLATFORM]) if credentials_file else None  # pyright: ignore[reportUnknownMemberType]
                return genai.Client(vertexai=True, project=base["project"], location=base["location"], credentials=credentials, http_options=options)
            options.base_url = base["host"]
            return genai.Client(api_key=key, http_options=options)


def _sdk(entry: Entry, timeout: float) -> Any:
    return _client(entry["protocol"], entry["base_url"], entry.get("api_key", ""), entry.get("credentials_file", ""), entry.get("proxy", ""), timeout)


def _create(method: Callable[..., Any], body: Body) -> Any:
    """Calls a Stainless-built create(); fields its version does not name yet go in extra_body."""
    named = inspect.signature(method).parameters
    known = {k: v for k, v in body.items() if k in named}
    extra = {k: v for k, v in body.items() if k not in named}
    return method(**known, **({"extra_body": extra} if extra else {}))


def _sdk_events(entry: Entry, body: Body, timeout: float, started: list[str], on_start: Callable[[str], None] | None = None) -> Iterator[Event]:
    """The provider's stream as event dicts; started receives the id of a background interaction once it exists."""
    client = _sdk(entry, timeout)
    match entry["protocol"]:
        case "anthropic":
            events = _create(client.messages.create, body)
        case "openai-responses":
            events = _create(client.responses.create, body)
        case _:
            events = client.interactions.create(**body)
    for event in events:
        data: Event = event.to_dict()
        interaction: dict[str, Any] = data.get("interaction") or {}
        if data.get("event_type") == "interaction.created" and isinstance(created := interaction.get("id"), str):
            started.append(created)
            if on_start:
                on_start(created)
        yield data


def _replay(entry: Entry, interaction_id: str, timeout: float) -> Iterator[Event]:
    for event in _sdk(entry, timeout).interactions.get(interaction_id, stream=True):
        yield event.to_dict()


def _failure(error: Exception) -> Exception:
    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    if isinstance(status, int) and status not in RETRY_STATUSES:
        return RuntimeError(f"HTTP {status}: {error}")
    return Retryable(f"{type(error).__name__}: {error}")


# The Interactions client raises its own error classes, which google-genai exports only from _interactions.
SDK_ERRORS = (anthropic.AnthropicError, openai.OpenAIError, GeminiNextGenAPIClientError, httpx2.HTTPError, OSError)
# How many times a background interaction whose stream was cut is read again before the cut is reported.
REPLAYS = 3


def stream(entry: Entry, body: Body, timeout: float = 1800, on_start: Callable[[str], None] | None = None) -> Reply:
    """on_start receives the id of a background interaction as soon as Google has created it."""
    reply = _streamed(entry, body, timeout, on_start)
    if not reply.text and not reply.refusal:
        where = f"（Interaction {reply.interaction_id}）" if reply.interaction_id else ""
        # Gemini may call search although the request offers no tools; the interaction then completes on that call.
        if reply.searches and "tools" not in body:
            raise RuntimeError(f"回答停在一次联网搜索的调用上，而这次请求没有提供搜索{where}；开启搜索后重发")
        # Google has also marked a background interaction completed with no output and no usage at all.
        raise Retryable("回答已结束，但没有正文" + where)
    return reply


def _streamed(entry: Entry, body: Body, timeout: float, on_start: Callable[[str], None] | None) -> Reply:
    read = READERS[entry["protocol"]]
    started: list[str] = []
    try:
        try:
            return read(_sdk_events(entry, body, timeout, started, on_start))
        except (Retryable, *SDK_ERRORS) as cut:
            if not started:
                raise
            last: Exception = cut
        # A background interaction goes on at Google after its stream is cut. It is read again from the start rather
        # than started again; each reading gets as far as the generation has got.
        for attempt in range(1, REPLAYS + 1):
            time.sleep(5 * attempt)
            try:
                return read(_replay(entry, started[0], timeout))
            except (Retryable, *SDK_ERRORS) as again:
                last = again
        raise Retryable(f"{type(last).__name__}: {last}（后台 Interaction {started[0]} 可能仍在 Google 那边生成）") from None
    except SDK_ERRORS as e:
        raise _failure(e) from None
    except RefreshError as e:
        raise RuntimeError(f"Google 凭据刷新失败：{e}。刷新令牌被撤销时，在 scripts 目录下运行 uv run google_oauth.py 重新授权。") from None


# OpenAI takes audio by format name, which for these two differs from the MIME subtype.
AUDIO_FORMATS = {"mpeg": "mp3", "x-wav": "wav"}


def part(piece: Piece, protocol: WireProtocol, role: str = "user") -> Body:
    """A piece of a message as the protocol's content part: text, or a file inline in base64 by its MIME type."""
    if isinstance(piece, str):
        if protocol == "openai-responses":
            return {"type": "output_text" if role == "assistant" else "input_text", "text": piece}
        return {"type": "text", "text": piece}
    raw = Path(piece.path).read_bytes()
    data = base64.b64encode(raw).decode()
    kind, _, subtype = piece.mime.partition("/")
    match protocol:
        case "gemini-interactions":
            return {"type": kind if kind in ("image", "audio", "video") else "document", "mime_type": piece.mime, "data": data}
        case "anthropic" if kind == "image":
            return {"type": "image", "source": {"type": "base64", "media_type": piece.mime, "data": data}}
        case "anthropic" if piece.mime == "application/pdf":
            return {"type": "document", "source": {"type": "base64", "media_type": piece.mime, "data": data}}
        case "anthropic" if kind == "text":
            return {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": raw.decode()}}
        case "anthropic":
            raise ValueError(f"Anthropic 的接口不接受 {piece.mime} 类型的文件：{piece.path}")
        case "openai-responses" if kind == "image":
            return {"type": "input_image", "image_url": f"data:{piece.mime};base64,{data}"}
        case "openai-responses" if kind == "audio":
            return {"type": "input_audio", "input_audio": {"data": data, "format": AUDIO_FORMATS.get(subtype, subtype)}}
        case "openai-responses":
            return {"type": "input_file", "filename": Path(piece.path).name, "file_data": f"data:{piece.mime};base64,{data}"}


def merged(segments: Iterable[Segment]) -> list[Segment]:
    """Adjacent text segments joined into one; a cached segment still ends where it ended."""
    out: list[Segment] = []
    for piece, cached in segments:
        match out:
            case [*_, (str(text), False)] if isinstance(piece, str):
                out[-1] = (text + piece, cached)
            case _:
                out.append((piece, cached))
    return out


def interactions_config(entry: Entry, effort: str | None) -> Body:
    return {"max_output_tokens": entry.get("max_tokens", GEMINI_MAX_OUTPUT)} | ({"thinking_level": effort} if effort else {})


def one_turn_body(entry: Entry, segments: list[Segment], effort: str | None) -> Body:
    """A body with segments as one user turn; cached marks the end of a prefix later calls reread (Anthropic only)."""
    model, protocol = entry["model"], entry["protocol"]
    match protocol:
        case "anthropic":
            ttl = entry.get("cache_ttl")
            marker = {"type": "ephemeral"} | ({"ttl": "1h"} if ttl == "1h" else {})
            blocks = [part(piece, protocol) | ({"cache_control": marker} if cached and ttl else {}) for piece, cached in segments]
            body: Body = {"model": model, "max_tokens": entry.get("max_tokens", 64000), "stream": True, "messages": [{"role": "user", "content": blocks}]}
            if effort:
                body |= {"thinking": {"type": "adaptive"}, "output_config": {"effort": effort}}
        case "openai-responses":
            parts = [part(piece, protocol) for piece, _ in merged((piece, False) for piece, _ in segments)]
            body = {"model": model, "input": [{"type": "message", "role": "user", "content": parts}], "stream": True}
            if effort:
                body["reasoning"] = {"effort": effort}
        case "gemini-interactions":
            # Agent Platform reads an input array only as steps. Background interactions must be stored.
            parts = [part(piece, protocol) for piece, _ in merged((piece, False) for piece, _ in segments)]
            body = {"model": model, "input": [{"type": "user_input", "content": parts}], "store": True, "background": True, "stream": True,
                    "generation_config": interactions_config(entry, effort)}
    return body


def call(entry: Entry, segments: list[Segment], effort: str | None, timeout: float = 1800) -> Reply:
    """effort None leaves the thinking settings out, so the model runs at its defaults."""
    return stream(entry, one_turn_body(entry, segments, effort), timeout)
