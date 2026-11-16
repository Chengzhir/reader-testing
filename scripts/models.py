"""Conversations with the models of the config, through each provider's official SDK: anthropic, openai, google-genai.

A conversation is a system instruction and a list of turns. Each turn the model answered keeps, beside its text and its
readable thinking, the model's own output as the endpoint returned it: Claude's content blocks (thinking with its
signature), the Responses API's output items (encrypted reasoning, search calls, messages), or Gemini's interaction id.
The endpoint that produced a turn gets that output back with later requests, whatever model, instruction or search
setting they use, and decides itself what of it the model reads; Gemini goes on from the latest interaction of the
endpoint. Turns from another endpoint, and turns whose signature or encrypted content the endpoint rejected, go with
their readable thinking before the answer: in an unsigned thinking block for Claude (or without the thinking block if
the endpoint rejects unsigned thinking blocks as well), in a <thinking> tag for GPT, and as an unsigned thought step
for Gemini.

Every request is streamed: relay gateways close connections that receive no bytes for a couple of minutes, as happens
during a non-streamed request to a long-thinking model. Gemini runs as a background interaction, so Google continues a
generation past its per-request limits, and a connection that is cut or falls silent is replaced by a new one that
resumes reading after the last event received.
"""
import base64
import functools
import inspect
import json
import mimetypes
import re
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict, cast

import anthropic
import httpx2
import openai
from google import genai
from google.auth.exceptions import RefreshError, TransportError
from google.genai import types as genai_types
from google.genai._interactions import GeminiNextGenAPIClientError
from google.oauth2.credentials import Credentials

from endpoints import Entry, WireProtocol


@dataclass(frozen=True, slots=True)
class Media:
    """A file the model reads as it is: as text when its bytes are UTF-8, whatever its extension, otherwise inline with
    the MIME type its extension gives."""
    path: str
    mime: str

    @classmethod
    def of(cls, path: str | Path) -> Media:
        if _utf8(Path(path).read_bytes()) is not None:
            return cls(str(path), "text/plain")
        mime = mimetypes.guess_type(path)[0]
        if not mime:
            raise ValueError(f"无法从扩展名判断 {path} 的文件类型")
        return cls(str(path), mime)


type Event = dict[str, Any]
type Usage = dict[str, Any]
type Body = dict[str, Any]
type Piece = str | Media
# A piece of a user turn, and whether a cache breakpoint closes it (Claude only).
type Segment = tuple[Piece, bool]

RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504, 529})
CLOUD_PLATFORM = "https://www.googleapis.com/auth/cloud-platform"
# The largest max_output_tokens Google accepts for Gemini 4.
GEMINI_MAX_OUTPUT = 1_048_576
ANTHROPIC_MAX_OUTPUT = 64_000
# A Google base URL: the host and API version, and for Agent Platform the project and location.
GOOGLE_BASE = re.compile(r"(?P<host>https?://[^/]+)/(?P<version>v[^/]+)(?:/projects/(?P<project>[^/]+)/locations/(?P<location>[^/]+))?/?")
# Seconds to wait before each retry: either resending a failed request, or reconnecting to a background interaction
# after a connection yielded no new event.
BACKOFF = (10, 20, 40, 80, 160)
# Seconds a connection may go without receiving a byte before it is treated as lost. Gemini may think for minutes
# between events, but Google still sends a byte every few seconds during the pauses: in a 1219 s generation measured on
# 2026-11-17, events were up to 290 s apart and this timeout never fired; another reading saw at most 40 s between
# bytes. A lost connection to a background interaction costs only a reconnect from the last event received, so its
# timeout can stay short; losing a Claude or GPT stream discards the generation in progress, so its timeout must outlast
# any pause in a working stream.
INTERACTION_IDLE = 120
STREAM_IDLE = 1800
# A search turn the server paused is continued at most this many times.
PAUSES = 5


class Retryable(Exception):
    """The exchange failed in a way the same request can get past: the connection, a gateway, a cut stream, capacity."""


class _Ended(Retryable):
    """Raised when Google ends a background interaction without an answer; reconnecting to the same interaction would
    return the same terminal state, so the request is sent again."""


class Truncated(RuntimeError):
    """The model stopped at the output limit, most often with its thinking; the same request tends to stop there again."""

    def __init__(self, detail: str) -> None:
        super().__init__(f"回答在输出上限处中断（{detail}），没有得到完整的回答。思考用掉了大部分输出时，用 --effort 调低推理强度后重发。")


class _Gone(Exception):
    """The previous interaction a request continues is no longer at Google."""


class _Unverified(RuntimeError):
    """The endpoint cannot verify a signature or an encrypted reasoning item the request handed back. where names the
    rejected part: Claude's message index, the id of a Responses item, or None for Gemini's server-side state."""

    def __init__(self, detail: str, where: int | str | None) -> None:
        super().__init__(detail)
        self.where = where


# The 400s an endpoint gives when it cannot read what was handed back of an earlier turn, as Anthropic's thinking
# troubleshooting page, OpenAI's Responses errors and Google's thought signature errors word them.
CLAUDE_UNVERIFIED = re.compile(r"messages\.(\d+)\.content\.\d+(?:\.thinking\.signature:|\b.*Invalid `(?:signature|data)` in `(?:thinking|redacted_thinking)` block)")
CLAUDE_MODIFIED = "blocks in the latest assistant message cannot be modified"
RESPONSES_ITEM = re.compile(r"\b(rs_[A-Za-z0-9_]+)")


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
    # The provider's own output, handed back with later turns: content blocks or output items.
    raw: tuple[dict[str, Any], ...] = ()
    paused: bool = False
    # The readable thinking (Claude's summarized thinking, a reasoning summary, Gemini's thought summaries).
    thinking: str = ""


class Origin(TypedDict):
    """The endpoint that produced an answer, which alone can read its raw output; model is kept for the record."""
    protocol: str
    base_url: str
    model: str


class Turn(TypedDict):
    role: Literal["user", "assistant"]
    text: str
    files: NotRequired[list[str]]
    # User turns: the pieces of the turn, each a text or a file, and whether a cache breakpoint closes it (Claude).
    segments: NotRequired[list[dict[str, Any]]]
    # User turns: an instruction added from this turn on, after the conversation's own system instruction.
    system: NotRequired[str]
    # Assistant turns.
    origin: NotRequired[Origin]
    thinking: NotRequired[str]
    raw: NotRequired[list[dict[str, Any]]]
    interaction_id: NotRequired[str]
    # The endpoint could not verify what it was handed back of this turn; the turn goes without its signature or
    # encrypted content from then on, or without its thinking block if the endpoint rejects unsigned thinking blocks.
    as_text: NotRequired[bool]
    drop_thinking: NotRequired[bool]
    usage: NotRequired[list[Usage]]


@dataclass(slots=True)
class Conversation:
    """A system instruction and turns; turns alternate user and assistant, a user turn last when sent. endpoint and
    model name the config entry the conversation is held with, so a later turn can go on with the same."""
    system: str = ""
    turns: list[Turn] = field(default_factory=lambda: list[Turn]())
    endpoint: str = ""
    model: str = ""

    def to_json(self) -> dict[str, Any]:
        return {"system": self.system, "endpoint": self.endpoint, "model": self.model, "turns": self.turns}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Conversation:
        return cls(data.get("system", ""), cast(list[Turn], data.get("turns", [])), data.get("endpoint", ""), data.get("model", ""))

    @classmethod
    def load(cls, path: Path) -> Conversation:
        return cls.from_json(json.loads(path.read_text()))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), ensure_ascii=False, indent=1))


def user_turn(segments: Sequence[Segment], system: str = "") -> Turn:
    """A user turn from text and files; the text of the turn is what a model shown it as text reads. system is an
    instruction that applies from this turn on."""
    pieces: list[dict[str, Any]] = [{"text": p} if isinstance(p, str) else {"file": p.path} for p, _ in segments]
    for piece, (_, cached) in zip(pieces, segments):
        if cached:
            piece["cache"] = True
    text = "".join(p for p, _ in segments if isinstance(p, str))
    turn: Turn = {"role": "user", "text": text, "segments": pieces}
    if system:
        turn["system"] = system
    return turn


def _segments(turn: Turn) -> list[Segment]:
    if "segments" in turn:
        return [((s["text"] if "text" in s else Media.of(s["file"])), bool(s.get("cache"))) for s in turn["segments"]]
    return [(turn["text"], False), *((Media.of(f), False) for f in turn.get("files", []))]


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
    thought = _Parts(sep="\n\n")
    searches = 0
    for ev in events:
        part = (ev.get("output_index"), ev.get("content_index"))
        match ev:
            case {"type": "response.output_text.delta", "delta": str(piece)}:
                parts.add(part, piece)
            case {"type": "response.reasoning_summary_text.delta", "delta": str(piece)}:
                thought.add((ev.get("output_index"), ev.get("summary_index")), piece)
            case {"type": "response.output_text.annotation.added", "annotation": {"type": "url_citation", **note}}:
                parts.cite(part, note, note.get("end_index"))
            case {"type": "response.output_item.added", "item": {"type": "web_search_call"}}:
                searches += 1
            case {"type": "response.incomplete", "response": response}:
                raise Truncated(json.dumps(response.get("incomplete_details") or {}, ensure_ascii=False))
            case {"type": "response.completed", "response": response}:
                text, citations = parts.assemble()
                return Reply(text, response.get("usage") or {}, searches=searches, citations=citations, raw=tuple(response.get("output") or ()),
                             thinking=thought.assemble()[0])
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
    thought = _Parts(sep="\n\n")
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
            case {"event_type": "step.delta", "delta": {"type": "thought_summary", "content": content}}:
                pieces: list[Any] = cast(list[Any], content) if isinstance(content, list) else [content]
                for summary in pieces:
                    if isinstance(summary, dict) and isinstance(piece := cast(dict[str, Any], summary).get("text"), str):
                        thought.add(ev.get("index"), piece)
            case {"event_type": "step.delta", "delta": {"type": "text_annotation_delta", **fields}}:
                if isinstance(piece := fields.get("text"), str):
                    parts.add(ev.get("index"), piece)
                notes: list[dict[str, Any]] = fields.get("annotations") or []
                for note in notes:
                    if note.get("type") == "url_citation":
                        parts.cite(ev.get("index"), note, note.get("end_index"))
            case {"event_type": "interaction.completed", "interaction": {"status": "failed" | "cancelled" as status} as interaction}:
                # The generation is over at Google: a new request, not another reading, can get past it.
                raise _Ended(f"interaction {status}: {json.dumps(interaction.get('errors') or interaction.get('error'), ensure_ascii=False)}")
            case {"event_type": "interaction.completed", "interaction": {"status": "incomplete"}}:
                raise Truncated("interaction incomplete")
            case {"event_type": "interaction.completed", "interaction": {"status": "completed"} as interaction}:
                text, citations = parts.assemble()
                return Reply(text, interaction.get("usage") or {}, interaction_id=interaction.get("id", interaction_id), searches=searches, citations=citations,
                             thinking=thought.assemble()[0])
            case {"event_type": "error"} | {"error": _}:
                raise _Ended(json.dumps(ev.get("error", ev), ensure_ascii=False))
            case _:
                pass
    raise Retryable("stream ended before interaction.completed")


def _read_anthropic(events: Iterable[Event]) -> Reply:
    # The content blocks are kept as streamed, so the turn can be handed back unchanged. A cited passage is a text
    # block of its own, so each citation goes at the end of its block.
    blocks: dict[int, dict[str, Any]] = {}
    parts = _Parts()
    searches = 0
    usage: Usage = {}
    stop: str | None = None
    details: dict[str, Any] | None = None
    for ev in events:
        index = ev.get("index")
        match ev:
            case {"type": "content_block_start", "content_block": {**started}} if isinstance(index, int):
                block = blocks[index] = dict(started)
                if block.get("type") == "server_tool_use":
                    searches += 1
            case {"type": "content_block_delta", "delta": {**delta}} if isinstance(index, int):
                block = blocks.setdefault(index, {"type": "text", "text": ""})
                match delta:
                    case {"type": "text_delta", "text": str(piece)}:
                        block["text"] = block.get("text", "") + piece
                        parts.add(index, piece)
                    case {"type": "thinking_delta", "thinking": str(piece)}:
                        block["thinking"] = block.get("thinking", "") + piece
                    case {"type": "signature_delta", "signature": str(piece)}:
                        block["signature"] = block.get("signature", "") + piece
                    case {"type": "input_json_delta", "partial_json": str(piece)}:
                        block["_partial"] = block.get("_partial", "") + piece
                    case {"type": "citations_delta", "citation": {**citation}}:
                        block.setdefault("citations", []).append(citation)
                        parts.cite(index, citation)
                    case _:
                        pass
            case {"type": "content_block_stop"} if isinstance(index, int) and index in blocks:
                block = blocks[index]
                if "_partial" in block:
                    partial = block.pop("_partial")
                    block["input"] = json.loads(partial) if partial else {}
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
                raw = tuple(blocks[i] for i in sorted(blocks))
                # A relay that does not run Anthropic's server tools hands web_search back as a call for the client.
                if stop == "tool_use" and any(b.get("type") == "tool_use" and b.get("name") == "web_search" for b in raw):
                    raise RuntimeError('接口把联网搜索当作要客户端执行的工具调用返回，没有执行搜索；在配置里给这个接口写 "search": false')
                thinking = "\n\n".join(b["thinking"] for b in raw if b.get("type") == "thinking" and b.get("thinking"))
                return Reply(text, usage, refusal, searches=searches, citations=citations, raw=raw, paused=stop == "pause_turn", thinking=thinking)
            case {"type": "error"}:
                raise _failed(ev.get("error", ev))
            case _:
                pass
    raise Retryable("stream ended before message_stop")


def _http(proxy: str, timeout: float) -> httpx2.Client:
    # The entry's own proxy setting decides; the environment's proxy variables are not read.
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


def _sdk_events(entry: Entry, body: Body) -> Iterator[Event]:
    """The stream of a Claude or GPT request as event dicts."""
    client = _sdk(entry, STREAM_IDLE)
    method = client.messages.create if entry["protocol"] == "anthropic" else client.responses.create
    for event in _create(method, body):
        yield event.to_dict()


def _interaction_events(entry: Entry, body: Body, on_start: Callable[[str], None] | None = None) -> Iterator[Event]:
    """Yield the events of a background interaction, creating it and reconnecting from the last event_id whenever a
    connection is cut or falls silent. Because Google replays the subsequent events that lack an event_id, leading
    events that match those already received after that event_id are skipped. on_start receives the interaction id.
    Since the generation continues at Google regardless of connection drops, the interaction is not created again;
    after len(BACKOFF) + 1 consecutive connections that yield no new event, stop with an error naming the interaction."""
    client = _sdk(entry, INTERACTION_IDLE)
    interaction_id: str | None = None
    after: str | None = None
    unmarked: list[Event] = []
    quiet = 0
    opening: Callable[[], Iterable[Any]] = functools.partial(client.interactions.create, **body)
    while True:
        again, fresh, cut = list(unmarked), False, None
        try:
            for event in opening():
                data: Event = event.to_dict()
                if again and data == again[0]:
                    again.pop(0)
                    continue
                again.clear()
                interaction: dict[str, Any] = data.get("interaction") or {}
                if interaction_id is None and data.get("event_type") == "interaction.created" and isinstance(created := interaction.get("id"), str):
                    interaction_id = created
                    if on_start:
                        on_start(created)
                if isinstance(mark := data.get("event_id"), str):
                    after, unmarked = mark, []
                else:
                    unmarked.append(data)
                fresh = True
                yield data
        except SDK_ERRORS as e:
            if interaction_id is None:
                raise
            cut = e
        if interaction_id is None:
            return
        quiet = 0 if fresh else quiet + 1
        if quiet > len(BACKOFF):
            reason = f"，最后一次报错：{type(cut).__name__}: {cut}" if cut else ""
            raise RuntimeError(f"连续 {quiet} 次连接均未读到后台 Interaction {interaction_id} 的新事件{reason}。该 Interaction 可能仍在 Google 服务端生成，可按此 ID 查询。")
        if quiet:
            time.sleep(BACKOFF[quiet - 1])
        opening = functools.partial(client.interactions.get, interaction_id, stream=True, last_event_id=after)


def _failure(error: Exception) -> Exception:
    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    if status == 404 and isinstance(error, GeminiNextGenAPIClientError):
        return _Gone(str(error))
    if status == 400 and (unverified := _unverified(error)):
        return unverified
    if isinstance(status, int) and status not in RETRY_STATUSES:
        return RuntimeError(f"HTTP {status}: {error}")
    return Retryable(f"{type(error).__name__}: {error}")


def _unverified(error: Exception) -> _Unverified | None:
    """A 400 that says the endpoint cannot verify what the request handed back, with the part it names."""
    detail = f"HTTP 400: {error}"
    if isinstance(error, anthropic.AnthropicError):
        if match := CLAUDE_UNVERIFIED.search(str(error)):
            return _Unverified(detail, int(match[1]))
        return _Unverified(detail, None) if CLAUDE_MODIFIED in str(error) else None
    if isinstance(error, openai.OpenAIError):
        if getattr(error, "code", None) == "invalid_encrypted_content":
            return _Unverified(detail, match[1] if (match := RESPONSES_ITEM.search(str(error))) else None)
        return None
    return _Unverified(detail, None) if "thought signature" in str(error).lower() else None


# The Interactions client raises its own error classes, which google-genai exports only from _interactions. A token
# request whose connection failed raises google-auth's TransportError; google-auth does not send it again.
SDK_ERRORS = (anthropic.AnthropicError, openai.OpenAIError, GeminiNextGenAPIClientError, TransportError, httpx2.HTTPError, OSError)


def stream(entry: Entry, body: Body, on_start: Callable[[str], None] | None = None) -> Reply:
    """One request; on_start receives the id of a background interaction as soon as Google has created it."""
    reply = _streamed(entry, body, on_start)
    if not reply.text and not reply.refusal and not reply.paused:
        where = f"（Interaction {reply.interaction_id}）" if reply.interaction_id else ""
        # Gemini may call search although the request offers no tools; the interaction then completes on that call.
        if reply.searches and "tools" not in body:
            raise RuntimeError(f"回答停在一次联网搜索的调用上，而这次请求没有提供搜索{where}；开启搜索后重发")
        # Google has also marked a background interaction completed with no output and no usage at all.
        raise Retryable("回答已结束，但没有正文" + where)
    return reply


def _streamed(entry: Entry, body: Body, on_start: Callable[[str], None] | None) -> Reply:
    try:
        match entry["protocol"]:
            case "gemini-interactions":
                return _read_interactions(_interaction_events(entry, body, on_start))
            case "anthropic":
                return _read_anthropic(_sdk_events(entry, body))
            case "openai-responses":
                return _read_responses(_sdk_events(entry, body))
    except SDK_ERRORS as e:
        raise _failure(e) from None
    except RefreshError as e:
        raise RuntimeError(f"Google 凭据刷新失败：{e}。刷新令牌被撤销时，在 scripts 目录下运行 uv run google_oauth.py 重新授权。") from None


# OpenAI takes audio by format name, which for these two differs from the MIME subtype.
AUDIO_FORMATS = {"mpeg": "mp3", "x-wav": "wav"}


def part(piece: Piece, protocol: WireProtocol, role: str = "user") -> Body:
    """A piece of a message as the protocol's content part: text, or a file inline in base64 by its MIME type. A file
    whose bytes are UTF-8 text goes as text, which every model reads, whatever MIME type its extension gives; Google's
    Interactions take no plain-text document."""
    if isinstance(piece, str):
        if protocol == "openai-responses":
            return {"type": "output_text" if role == "assistant" else "input_text", "text": piece}
        return {"type": "text", "text": piece}
    raw = Path(piece.path).read_bytes()
    if (text := _utf8(raw)) is not None:
        return part(text, protocol, role)
    kind, _, subtype = piece.mime.partition("/")
    data = base64.b64encode(raw).decode()
    match protocol:
        case "gemini-interactions":
            return {"type": kind if kind in ("image", "audio", "video") else "document", "mime_type": piece.mime, "data": data}
        case "anthropic" if kind == "image":
            return {"type": "image", "source": {"type": "base64", "media_type": piece.mime, "data": data}}
        case "anthropic" if piece.mime == "application/pdf":
            return {"type": "document", "source": {"type": "base64", "media_type": piece.mime, "data": data}}
        case "anthropic":
            raise ValueError(f"Anthropic 的接口不接受 {piece.mime} 类型的文件：{piece.path}")
        case "openai-responses" if kind == "image":
            return {"type": "input_image", "image_url": f"data:{piece.mime};base64,{data}"}
        case "openai-responses" if kind == "audio":
            return {"type": "input_audio", "input_audio": {"data": data, "format": AUDIO_FORMATS.get(subtype, subtype)}}
        case "openai-responses":
            return {"type": "input_file", "filename": Path(piece.path).name, "file_data": f"data:{piece.mime};base64,{data}"}


def _utf8(raw: bytes) -> str | None:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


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


def search_tools(protocol: WireProtocol) -> list[Body]:
    match protocol:
        case "gemini-interactions":
            # url_context reads the pages the model names or finds; Google pairs it with search.
            return [{"type": "google_search"}, {"type": "url_context"}]
        case "openai-responses":
            return [{"type": "web_search"}]
        case "anthropic":
            return [{"type": "web_search_20250305", "name": "web_search", "max_uses": 5}]


def origin(entry: Entry) -> Origin:
    return {"protocol": entry["protocol"], "base_url": entry["base_url"], "model": entry["model"]}


def _same_endpoint(turn: Turn, entry: Entry) -> bool:
    """Whether the answer came from the endpoint the request goes to, which reads its output unless it has rejected it."""
    made = turn.get("origin")
    return made is not None and made["protocol"] == entry["protocol"] and made["base_url"] == entry["base_url"] and not turn.get("as_text")


def _as_text(turn: Turn) -> str:
    """An answer for GPT when it cannot read the turn's raw output: the thinking in a <thinking> tag, then the answer."""
    thinking = turn.get("thinking", "")
    return f"<thinking>\n{thinking}\n</thinking>\n\n{turn['text']}" if thinking else turn["text"]


def _anthropic_unsigned(turn: Turn) -> list[Body]:
    """An answer for Claude without a signature: an unsigned thinking block (unless dropped), then the text."""
    thinking = "" if turn.get("drop_thinking") else turn.get("thinking", "")
    blocks: list[Body] = [{"type": "thinking", "thinking": thinking}] if thinking else []
    if turn["text"] or not blocks:
        blocks.append({"type": "text", "text": turn["text"]})
    return blocks


def _instructions(conv: Conversation) -> str:
    """The system instruction and every instruction a user turn has added, for an endpoint that takes one instruction."""
    return "\n\n".join(s for s in [conv.system, *(t.get("system", "") for t in conv.turns if t["role"] == "user")] if s)


def _marker(entry: Entry) -> Body | None:
    ttl = entry.get("cache_ttl")
    return ({"type": "ephemeral"} | ({"ttl": "1h"} if ttl == "1h" else {})) if ttl else None


def _anthropic_messages(entry: Entry, conv: Conversation, advance: bool) -> list[Body]:
    """The messages. An answer of this endpoint goes as it came; an instruction a user turn adds follows that turn as a
    mid-conversation system message. Breakpoints go where the segments mark them and, unless
    the last turn should not be cached, at the end of the last user turn."""
    marker = _marker(entry)
    messages: list[Body] = []
    last_user = max((i for i, t in enumerate(conv.turns) if t["role"] == "user"), default=-1)
    for i, turn in enumerate(conv.turns):
        if turn["role"] == "assistant":
            raw = turn.get("raw") or []
            replay = _same_endpoint(turn, entry) and bool(raw)
            messages.append({"role": "assistant", "content": [dict(b) for b in raw] if replay else _anthropic_unsigned(turn)})
            continue
        blocks = [part(piece, "anthropic") | ({"cache_control": marker} if cached and marker else {}) for piece, cached in _segments(turn)]
        if marker and advance and i == last_user and blocks and "cache_control" not in blocks[-1]:
            blocks[-1] = blocks[-1] | {"cache_control": marker}
        messages.append({"role": "user", "content": blocks})
        if system := turn.get("system"):
            messages.append({"role": "system", "content": system})
    # Anthropic takes at most four breakpoints; the earliest go first, the latest ones are where later calls read.
    marked = [b for m in messages if isinstance(content := m["content"], list) for b in cast(list[Body], content) if "cache_control" in b]
    for block in marked[:-4]:
        del block["cache_control"]
    return messages


def _responses_input(conv: Conversation, entry: Entry) -> list[Body]:
    items: list[Body] = []
    for turn in conv.turns:
        if turn["role"] == "assistant":
            if _same_endpoint(turn, entry) and (raw := turn.get("raw")):
                items += [dict(item) for item in raw]
            else:
                items.append({"type": "message", "role": "assistant", "content": [part(_as_text(turn), "openai-responses", "assistant")]})
            continue
        pieces = [part(piece, "openai-responses") for piece, _ in merged((p, False) for p, _ in _segments(turn))]
        items.append({"type": "message", "role": "user", "content": pieces})
    return items


def _interactions_input(conv: Conversation, entry: Entry) -> tuple[str | None, list[Body]]:
    """The interaction to go on from, the latest of this endpoint, and the turns after it as steps; the whole
    conversation as steps when there is none."""
    start, previous = 0, None
    for i, turn in enumerate(conv.turns):
        if turn["role"] == "assistant" and _same_endpoint(turn, entry) and turn.get("interaction_id"):
            start, previous = i + 1, turn.get("interaction_id")
    return previous, [step for turn in conv.turns[start:] for step in _interactions_steps(turn)]


def _interactions_steps(turn: Turn) -> list[Body]:
    if turn["role"] == "user":
        return [{"type": "user_input", "content": [part(piece, "gemini-interactions") for piece, _ in merged((p, False) for p, _ in _segments(turn))]}]
    # Gemini reads a thought step that has no signature, so another model's thinking goes as one before its answer.
    thought = [{"type": "thought", "summary": [{"type": "text", "text": thinking}]}] if (thinking := turn.get("thinking")) else []
    return [*thought, {"type": "model_output", "content": [part(turn["text"], "gemini-interactions")]}]


def body(entry: Entry, conv: Conversation, effort: str | None, search: bool, advance: bool = True, continuing: Reply | None = None) -> Body:
    """The request for the conversation's last user turn. An endpoint that can search is offered the tool on every
    turn, so the tools stay the same through the conversation; search False turns it off for this turn with tool_choice.
    advance False leaves the cache breakpoints where the earlier turns put them (the last turn of a run). continuing is
    a paused answer to go on with (Claude)."""
    model, protocol = entry["model"], entry["protocol"]
    tools = search_tools(protocol) if entry.get("search", True) else None
    off = tools is not None and not search
    match protocol:
        case "anthropic":
            messages = _anthropic_messages(entry, conv, advance)
            if continuing:
                messages.append({"role": "assistant", "content": [dict(b) for b in continuing.raw]})
            out: Body = {"model": model, "max_tokens": entry.get("max_tokens", ANTHROPIC_MAX_OUTPUT), "stream": True, "messages": messages}
            if conv.system:
                out["system"] = conv.system
            if effort:
                # The summarized thinking is what another endpoint is shown of this turn.
                out |= {"thinking": {"type": "adaptive", "display": "summarized"}, "output_config": {"effort": effort}}
            if off:
                out["tool_choice"] = {"type": "none"}
        case "openai-responses":
            out = {"model": model, "input": _responses_input(conv, entry), "stream": True, "store": False, "include": ["reasoning.encrypted_content"],
                   "reasoning": {"summary": "auto"} | ({"effort": effort} if effort else {})}
            if instructions := _instructions(conv):
                out["instructions"] = instructions
            if "max_tokens" in entry:
                out["max_output_tokens"] = entry["max_tokens"]
            if off:
                out["tool_choice"] = "none"
        case "gemini-interactions":
            previous, steps = _interactions_input(conv, entry)
            generation: Body = {"max_output_tokens": entry.get("max_tokens", GEMINI_MAX_OUTPUT), "thinking_summaries": "auto"}
            if effort:
                generation["thinking_level"] = effort
            if off:
                generation["tool_choice"] = "none"
            # Background interactions must be stored. Google does not carry the system instruction, the tools or the
            # generation settings over from the previous interaction.
            out = {"model": model, "input": steps, "store": True, "background": True, "stream": True, "generation_config": generation}
            if instructions := _instructions(conv):
                out["system_instruction"] = instructions
            if previous:
                out["previous_interaction_id"] = previous
    if tools:
        out["tools"] = tools
    return out


def send(entry: Entry, conv: Conversation, effort: str | None, search: bool = False, advance: bool = True,
         on_start: Callable[[str], None] | None = None, on_retry: Callable[[int, Exception], None] | None = None) -> Reply:
    """Answers the conversation's last user turn. Failures a later attempt can get past are sent again after BACKOFF;
    a paused search turn is continued. Once per call, an interaction Google no longer keeps, or a part of an earlier
    turn the endpoint cannot verify, sends the turns concerned as text, as the conversation sends them from then on.
    The answer is not added to the conversation: answered() does that."""
    reply: Reply | None = None
    rebuilt = False
    for _ in range(PAUSES + 1):
        attempt = 0
        while True:
            request = body(entry, conv, effort, search, advance, reply if reply and reply.paused else None)
            try:
                part_reply = stream(entry, request, on_start)
                break
            except _Gone as e:
                # Only an interaction the request went on from can be gone; a 404 otherwise is a wrong model or address.
                if rebuilt or "previous_interaction_id" not in request:
                    raise RuntimeError(str(e)) from None
                _send_as_text(conv, entry, None)
                rebuilt = True
            except _Unverified as e:
                # Each part the endpoint names goes as text; the error stands once nothing more can.
                if not _send_as_text(conv, entry, e.where):
                    raise RuntimeError(str(e)) from None
            except Retryable as e:
                if attempt >= len(BACKOFF):
                    raise
                if on_retry:
                    on_retry(attempt + 1, e)
                time.sleep(BACKOFF[attempt])
                attempt += 1
        if reply and reply.paused:
            part_reply = _joined(reply, part_reply)
        reply = part_reply
        if not reply.paused:
            return reply
    assert reply is not None
    return reply


def _has_claude_signature(turn: Turn, entry: Entry) -> bool:
    return _same_endpoint(turn, entry) and any(
        (b.get("type") == "thinking" and b.get("signature")) or b.get("type") == "redacted_thinking"
        for b in (turn.get("raw") or [])
    )


def _has_claude_thinking(turn: Turn) -> bool:
    return not turn.get("drop_thinking") and (
        bool(turn.get("thinking")) or any(b.get("type") == "thinking" for b in (turn.get("raw") or []))
    )


def _send_as_text(conv: Conversation, entry: Entry, where: int | str | None) -> bool:
    """Downgrades earlier answers after a 400 and returns whether any changed. For Claude, a thinking block is bound to
    the blocks before it, so the answer at the message index the error names is downgraded with every later answer (or
    every answer when a mid-conversation system message shifts message indices): first by stripping signatures into
    unsigned thinking blocks, and if the endpoint rejects unsigned thinking blocks as well, by dropping the thinking
    blocks. A Responses item is verified on its own, so only the answer holding it goes as text. where None on Gemini
    rebuilds the whole conversation without previous_interaction_id."""
    if entry["protocol"] == "anthropic":
        in_scope = [
            i for i, t in enumerate(conv.turns)
            if t["role"] == "assistant" and (not isinstance(where, int) or any(u.get("system") for u in conv.turns) or i >= where)
        ]
        if signed := [i for i in in_scope if _has_claude_signature(conv.turns[i], entry)]:
            for i in signed:
                conv.turns[i]["as_text"] = True
            return True
        if thinking := [i for i in in_scope if _has_claude_thinking(conv.turns[i])]:
            for i in thinking:
                conv.turns[i]["as_text"] = True
                conv.turns[i]["drop_thinking"] = True
            return True
        return False
    answers = [i for i, t in enumerate(conv.turns) if t["role"] == "assistant" and _same_endpoint(t, entry)]
    match where:
        case str():
            marked = [i for i in answers if any(item.get("id") == where for item in conv.turns[i].get("raw") or [])]
        case _:
            marked = answers
    for i in marked:
        conv.turns[i]["as_text"] = True
    return bool(marked)


def _joined(first: Reply, rest: Reply) -> Reply:
    """A paused Claude turn and its continuation as one answer."""
    offset = len(first.text)
    citations = first.citations + tuple(Citation(c.end + offset, c.url, c.title) for c in rest.citations)
    usage = {"iterations": [first.usage, rest.usage]}
    thinking = "\n\n".join(t for t in (first.thinking, rest.thinking) if t)
    return Reply(first.text + rest.text, usage, rest.refusal, None, first.searches + rest.searches, citations, first.raw + rest.raw, rest.paused, thinking)


def answered(conv: Conversation, entry: Entry, reply: Reply) -> Turn:
    """Adds the answer to the conversation, with what it takes to hand its output back next time."""
    turn: Turn = {"role": "assistant", "text": reply.text, "origin": origin(entry), "usage": [reply.usage]}
    if reply.thinking:
        turn["thinking"] = reply.thinking
    if reply.raw:
        turn["raw"] = [dict(r) for r in reply.raw]
    if reply.interaction_id:
        turn["interaction_id"] = reply.interaction_id
    conv.turns.append(turn)
    return turn
