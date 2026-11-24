"""Streamed requests to the three HTTP APIs through each provider's official SDK: anthropic, openai, google-genai.

Every request is streamed: relay gateways close connections that receive no bytes for a couple of minutes, as happens
during a non-streamed request to a long-thinking model. Gemini runs as a background interaction, so Google continues a
generation past its per-request limits, and a connection that is cut or falls silent is replaced by a new one that
resumes reading after the last event received.
"""

import functools
import inspect
import json
import re
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Any, cast

import anthropic
import httpx2
import openai
from google import genai
from google.auth.exceptions import RefreshError, TransportError
from google.genai import types as genai_types
from google.genai._interactions import GeminiNextGenAPIClientError
from google.oauth2.credentials import Credentials

from reader_testing.endpoints import Entry
from reader_testing.replies import (
    BACKOFF,
    RETRY_STATUSES,
    Body,
    Citation,
    Event,
    Gone,
    Reply,
    Retryable,
    Truncated,
    Unverified,
    Usage,
)

CLOUD_PLATFORM = "https://www.googleapis.com/auth/cloud-platform"
# A Google base URL: the host and API version, and for Agent Platform the project and location.
GOOGLE_BASE = re.compile(
    r"(?P<host>https?://[^/]+)/(?P<version>v[^/]+)(?:/projects/(?P<project>[^/]+)/locations/(?P<location>[^/]+))?/?"
)
# Seconds a connection may go without receiving a byte before it is treated as lost. Gemini may think for minutes
# between events, but Google still sends a byte every few seconds during the pauses: in a 1219 s generation measured on
# 2026-11-17, events were up to 290 s apart and this timeout never fired; another reading saw at most 40 s between
# bytes. A lost connection to a background interaction costs only a reconnect from the last event received, so its
# timeout can stay short; losing a Claude or GPT stream discards the generation in progress, so its timeout must outlast
# any pause in a working stream.
INTERACTION_IDLE = 120
STREAM_IDLE = 1800


class _Ended(Retryable):
    """Raised when Google ends a background interaction without an answer; reconnecting to the same interaction would
    return the same terminal state, so the request is sent again."""


# The 400s an endpoint gives when it cannot read what was handed back of an earlier turn, as Anthropic's thinking
# troubleshooting page, OpenAI's Responses errors and Google's thought signature errors word them.
CLAUDE_UNVERIFIED = re.compile(
    r"messages\.(\d+)\.content\.\d+(?:\.thinking\.signature:|\b.*Invalid `(?:signature|data)` in `(?:thinking|redacted_thinking)` block)"
)
CLAUDE_MODIFIED = "blocks in the latest assistant message cannot be modified"
RESPONSES_ITEM = re.compile(r"\b(rs_[A-Za-z0-9_]+)")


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

    def cite(self, key: object, note: dict[str, Any], end: int | None = None) -> None:
        if isinstance(url := note.get("url"), str):
            self.pieces.setdefault(key, [])
            self.marks.setdefault(key, []).append(
                (
                    end,
                    url,
                    str(note.get("title") or url),
                )
            )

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
            citations += [
                Citation(len(text) + self._local(part, end), url, title)
                for end, url, title in self.marks.get(key, [])
            ]
            text += part
        return text, tuple(citations)


def _failed(error: object) -> Retryable:
    return Retryable(json.dumps(error, ensure_ascii=False))


def _read_responses(events: Iterable[Event]) -> Reply:
    # With web search the answer may come as several message items, a short one before the searches.
    parts = _Parts(sep="\n\n")
    thought = _Parts(sep="\n\n")
    refusal = ""
    searches = 0
    for ev in events:
        part = (ev.get("output_index"), ev.get("content_index"))
        match ev:
            case {"type": "response.output_text.delta", "delta": str(piece)}:
                parts.add(part, piece)
            case {"type": "response.refusal.delta", "delta": str(piece)}:
                refusal += piece
            case {"type": "response.reasoning_summary_text.delta", "delta": str(piece)}:
                thought.add((ev.get("output_index"), ev.get("summary_index")), piece)
            case {
                "type": "response.output_text.annotation.added",
                "annotation": {"type": "url_citation", **note},
            }:
                parts.cite(part, note, note.get("end_index"))
            case {
                "type": "response.output_item.added",
                "item": {"type": "web_search_call"},
            }:
                searches += 1
            case {"type": "response.incomplete", "response": response}:
                raise Truncated(
                    json.dumps(
                        response.get("incomplete_details") or {}, ensure_ascii=False
                    )
                )
            case {"type": "response.completed"} if refusal:
                # A refusal comes in place of the answer that a JSON schema asked for; sending it again gets the same.
                raise RuntimeError(f"模型拒绝回答：{refusal}")
            case {"type": "response.completed", "response": response}:
                text, citations = parts.assemble()
                return Reply(
                    text,
                    (response.get("usage") or {},),
                    searches=searches,
                    citations=citations,
                    raw=tuple(response.get("output") or ()),
                    thinking=thought.assemble()[0],
                )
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
            case {
                "event_type": "interaction.created",
                "interaction": {"id": str(created)},
            }:
                interaction_id = created
            case {"event_type": "step.start", "step": {"type": "google_search_call"}}:
                searches += 1
            case {
                "event_type": "step.delta",
                "delta": {"type": "text", "text": str(piece)},
            }:
                parts.add(ev.get("index"), piece)
            case {
                "event_type": "step.delta",
                "delta": {"type": "thought_summary", "content": content},
            }:
                pieces: list[Any] = (
                    cast(list[Any], content) if isinstance(content, list) else [content]
                )
                for summary in pieces:
                    if isinstance(summary, dict) and isinstance(
                        piece := cast(dict[str, Any], summary).get("text"), str
                    ):
                        thought.add(ev.get("index"), piece)
            case {
                "event_type": "step.delta",
                "delta": {"type": "text_annotation_delta", **fields},
            }:
                if isinstance(piece := fields.get("text"), str):
                    parts.add(ev.get("index"), piece)
                notes: list[dict[str, Any]] = fields.get("annotations") or []
                for note in notes:
                    if note.get("type") == "url_citation":
                        parts.cite(ev.get("index"), note, note.get("end_index"))
            case {
                "event_type": "interaction.completed",
                "interaction": {
                    "status": "failed" | "cancelled" as status
                } as interaction,
            }:
                # The generation is over at Google: a new request, not another reading, can get past it.
                raise _Ended(
                    f"interaction {status}: {json.dumps(interaction.get('errors') or interaction.get('error'), ensure_ascii=False)}"
                )
            case {
                "event_type": "interaction.completed",
                "interaction": {"status": "incomplete"},
            }:
                raise Truncated("interaction incomplete")
            case {
                "event_type": "interaction.completed",
                "interaction": {"status": "completed"} as interaction,
            }:
                text, citations = parts.assemble()
                return Reply(
                    text,
                    (interaction.get("usage") or {},),
                    interaction_id=interaction.get("id", interaction_id),
                    searches=searches,
                    citations=citations,
                    thinking=thought.assemble()[0],
                )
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
            case {
                "type": "content_block_start",
                "content_block": {**started},
            } if isinstance(index, int):
                block = blocks[index] = dict(started)
                if block.get("type") == "server_tool_use":
                    searches += 1
            case {"type": "content_block_delta", "delta": {**delta}} if isinstance(
                index, int
            ):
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
            case {"type": "content_block_stop"} if (
                isinstance(index, int) and index in blocks
            ):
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
                refusal = (
                    ((details or {}).get("category") or "unnamed")
                    if stop == "refusal"
                    else None
                )
                text, citations = parts.assemble()
                raw = tuple(blocks[i] for i in sorted(blocks))
                # A relay that does not run Anthropic's server tools hands web_search back as a call for the client.
                if stop == "tool_use" and any(
                    b.get("type") == "tool_use" and b.get("name") == "web_search"
                    for b in raw
                ):
                    raise RuntimeError(
                        '接口将联网搜索作为待客户端执行的工具调用返回，未在服务端执行；请在该接口配置中设置 "search": false'
                    )
                thinking = "\n\n".join(
                    b["thinking"]
                    for b in raw
                    if b.get("type") == "thinking" and b.get("thinking")
                )
                return Reply(
                    text,
                    (usage,),
                    refusal,
                    searches=searches,
                    citations=citations,
                    raw=raw,
                    paused=stop == "pause_turn",
                    thinking=thinking,
                )
            case {"type": "error"}:
                raise _failed(ev.get("error", ev))
            case _:
                pass
    raise Retryable("stream ended before message_stop")


def _http(proxy: str, timeout: float) -> httpx2.Client:
    # The entry's own proxy setting decides; the environment's proxy variables are not read.
    return httpx2.Client(proxy=proxy or None, trust_env=False, timeout=timeout)


@functools.cache
def _client(
    protocol: str,
    base_url: str,
    key: str,
    credentials_file: str,
    proxy: str,
    timeout: float,
) -> Any:
    match protocol:
        case "anthropic":
            # The config names the versioned REST base, as relays document it; the SDK adds /v1 itself.
            return anthropic.Anthropic(
                api_key=key,
                base_url=base_url.rstrip("/").removesuffix("/v1"),
                max_retries=0,
                http_client=_http(proxy, timeout),
            )
        case "openai-responses":
            return openai.OpenAI(
                api_key=key,
                base_url=base_url,
                max_retries=0,
                http_client=_http(proxy, timeout),
            )
        case _:
            if not (base := GOOGLE_BASE.fullmatch(base_url)):
                raise RuntimeError(f"无法识别的 Google 接口地址：{base_url}")
            # attempts counts the first request: 1 turns off the retries the Interactions client makes by default.
            options = genai_types.HttpOptions(
                api_version=base["version"],
                timeout=int(timeout * 1000),
                client_args={"proxy": proxy or None, "trust_env": False},
                retry_options=genai_types.HttpRetryOptions(attempts=1),
            )
            if base["project"]:
                # google-auth leaves the parameters of this classmethod unannotated.
                credentials = (
                    Credentials.from_authorized_user_file(  # pyright: ignore[reportUnknownMemberType]
                        credentials_file, [CLOUD_PLATFORM]
                    )
                    if credentials_file
                    else None
                )
                return genai.Client(
                    vertexai=True,
                    project=base["project"],
                    location=base["location"],
                    credentials=credentials,
                    http_options=options,
                )
            options.base_url = base["host"]
            return genai.Client(api_key=key, http_options=options)


def _sdk(entry: Entry, timeout: float) -> Any:
    return _client(
        entry["protocol"],
        entry.get("base_url", ""),
        entry.get("api_key", ""),
        entry.get("credentials_file", ""),
        entry.get("proxy", ""),
        timeout,
    )


def _create(method: Callable[..., Any], body: Body) -> Any:
    """Calls a Stainless-built create(); fields its version does not name yet go in extra_body."""
    named = inspect.signature(method).parameters
    known = {k: v for k, v in body.items() if k in named}
    extra = {k: v for k, v in body.items() if k not in named}
    return method(**known, **({"extra_body": extra} if extra else {}))


def _sdk_events(entry: Entry, body: Body, client: Any = None) -> Iterator[Event]:
    """The stream of a Claude or GPT request as event dicts."""
    sdk = _sdk(entry, STREAM_IDLE) if client is None else client
    method = (
        sdk.messages.create
        if entry["protocol"] == "anthropic"
        else sdk.responses.create
    )
    for event in _create(method, body):
        yield event.to_dict()


@dataclass(slots=True)
class _Cursor:
    """Where a reading of a background interaction stands: the last event_id received, and the events after it that
    carry none, which Google sends again on the next connection."""

    after: str | None = None
    unmarked: list[Event] = field(default_factory=lambda: list[Event]())

    def new(self, events: Iterable[Any]) -> Iterator[Event]:
        again = list(self.unmarked)
        for event in events:
            data: Event = event.to_dict()
            if again and data == again[0]:
                again.pop(0)
                continue
            again.clear()
            if isinstance(mark := data.get("event_id"), str):
                self.after, self.unmarked = mark, []
            else:
                self.unmarked.append(data)
            yield data


def _interaction_events(
    entry: Entry,
    body: Body,
    on_start: Callable[[str], None] | None = None,
    client: Any = None,
) -> Iterator[Event]:
    """Yield the events of a background interaction in two phases: create it, then reconnect from the last event_id
    whenever a connection is cut or falls silent. Because Google replays unmarked events after that event_id, _Cursor
    skips matching leading events. Since the generation continues at Google regardless of connection drops, the
    interaction is not created again; non-retryable errors while reconnecting fail immediately without misreporting a
    missing previous interaction, and after len(BACKOFF) + 1 consecutive connections that yield no new event, stop with
    an error naming the interaction.
    """
    sdk = _sdk(entry, INTERACTION_IDLE) if client is None else client
    cursor = _Cursor()
    interaction_id: str | None = None
    # Phase 1: until Google reports the interaction, a failure belongs to create() and propagates directly.
    try:
        for data in cursor.new(sdk.interactions.create(**body)):
            interaction: dict[str, Any] = data.get("interaction") or {}
            if (
                interaction_id is None
                and data.get("event_type") == "interaction.created"
                and isinstance(created := interaction.get("id"), str)
            ):
                interaction_id = created
                if on_start:
                    on_start(f"interaction {created}")
            yield data
    except SDK_ERRORS:
        if interaction_id is None:
            raise
    if interaction_id is None:
        return
    # Phase 2: the generation is running at Google; replace lost connections until a terminal event stops the reader.
    quiet = 0
    while True:
        fresh, cut = False, None
        try:
            for data in cursor.new(
                sdk.interactions.get(
                    interaction_id, stream=True, last_event_id=cursor.after
                )
            ):
                fresh = True
                yield data
        except SDK_ERRORS as e:
            # A non-retryable status on get(), 404 included, is this interaction's own error, not previous_interaction_id.
            if not isinstance(failure := _failure(e), Retryable):
                raise RuntimeError(
                    f"读取后台 Interaction {interaction_id} 失败：{failure}"
                ) from None
            cut = e
        quiet = 0 if fresh else quiet + 1
        if quiet > len(BACKOFF):
            reason = f"，最后一次报错：{type(cut).__name__}: {cut}" if cut else ""
            raise RuntimeError(
                f"连续 {quiet} 次连接均未读到后台 Interaction {interaction_id} 的新事件{reason}。该 Interaction 可能仍在 Google 服务端生成，可按此 ID 查询。"
            )
        if quiet:
            time.sleep(BACKOFF[quiet - 1])


def _failure(error: Exception) -> Exception:
    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    if status == 404 and isinstance(error, GeminiNextGenAPIClientError):
        return Gone(str(error))
    if status == 400 and (unverified := _unverified(error)):
        return unverified
    if isinstance(status, int) and status not in RETRY_STATUSES:
        return RuntimeError(f"HTTP {status}: {error}")
    return Retryable(f"{type(error).__name__}: {error}")


def _unverified(error: Exception) -> Unverified | None:
    """A 400 that says the endpoint cannot verify what the request handed back, with the part it names."""
    detail = f"HTTP 400: {error}"
    if isinstance(error, anthropic.AnthropicError):
        if match := CLAUDE_UNVERIFIED.search(str(error)):
            return Unverified(detail, int(match[1]))
        return Unverified(detail, None) if CLAUDE_MODIFIED in str(error) else None
    if isinstance(error, openai.OpenAIError):
        if getattr(error, "code", None) == "invalid_encrypted_content":
            return Unverified(
                detail,
                match[1] if (match := RESPONSES_ITEM.search(str(error))) else None,
            )
        return None
    return (
        Unverified(detail, None) if "thought signature" in str(error).lower() else None
    )


# The Interactions client raises its own error classes, which google-genai exports only from _interactions. A token
# request whose connection failed raises google-auth's TransportError; google-auth does not send it again.
SDK_ERRORS = (
    anthropic.AnthropicError,
    openai.OpenAIError,
    GeminiNextGenAPIClientError,
    TransportError,
    httpx2.HTTPError,
    OSError,
)


def stream(
    entry: Entry, body: Body, on_start: Callable[[str], None] | None = None
) -> Reply:
    """One request; on_start is told of a background interaction, by its id, as soon as Google has created it."""
    try:
        reply = _streamed(entry, body, on_start)
    except Gone as e:
        # Only an interaction the request went on from can be gone; a 404 otherwise is a wrong model or address.
        if "previous_interaction_id" not in body:
            raise RuntimeError(str(e)) from None
        raise
    if not reply.text and not reply.refusal and not reply.paused:
        where = (
            f"（Interaction {reply.interaction_id}）" if reply.interaction_id else ""
        )
        # Gemini may call search although the request offers no tools; the interaction then completes on that call.
        if reply.searches and "tools" not in body:
            raise RuntimeError(
                f"回答停在一次联网搜索的调用上，而这次请求没有提供搜索{where}；开启搜索后重发"
            )
        # Google has also marked a background interaction completed with no output and no usage at all.
        raise Retryable("回答已结束，但没有正文" + where)
    return reply


def _streamed(
    entry: Entry, body: Body, on_start: Callable[[str], None] | None
) -> Reply:
    # Build the client before catching SDK_ERRORS so local config/credential file errors (e.g. FileNotFoundError) fail
    # immediately rather than being retried as transient network OSErrors.
    protocol = entry["protocol"]
    if protocol in ("antigravity-cli", "claude-cli"):
        raise ValueError(f"{protocol} 的轮次不由 streams.stream 发送")
    client = _sdk(
        entry, INTERACTION_IDLE if protocol == "gemini-interactions" else STREAM_IDLE
    )
    try:
        match protocol:
            case "gemini-interactions":
                return _read_interactions(
                    _interaction_events(entry, body, on_start, client)
                )
            case "anthropic":
                return _read_anthropic(_sdk_events(entry, body, client))
            case "openai-responses":
                return _read_responses(_sdk_events(entry, body, client))
    except SDK_ERRORS as e:
        raise _failure(e) from None
    except RefreshError as e:
        raise RuntimeError(
            f"Google 凭据刷新失败：{e}。刷新令牌被撤销时，在 scripts 目录下运行 uv run google_oauth.py 重新授权。"
        ) from None
