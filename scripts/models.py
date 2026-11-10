"""Streamed calls to reader models over four wire protocols. Streaming keeps relay gateways from closing a
request that sends no bytes for a couple of minutes, which a long-thinking model does when not streamed."""
import http.client
import json
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any, cast

from endpoints import Entry, access_token, opener

type Event = dict[str, Any]
type Usage = dict[str, Any]
type Body = dict[str, Any]
type Segment = tuple[str, bool]
type StreamReader = Callable[[Iterable[Event]], Reply]

RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504, 529})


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
    # Google's token for resuming an answer that reached the per-request decode limit.
    continuation: str | None = None

    def followed_by(self, rest: "Reply", cumulative_usage: bool) -> "Reply":
        """This answer with the part decoded after it; rest's usage already counts this part when cumulative."""
        usage = rest.usage if cumulative_usage else _summed(self.usage, rest.usage)
        shifted = tuple(Citation(c.end + len(self.text), c.url, c.title) for c in rest.citations)
        return Reply(self.text + rest.text, usage, rest.refusal, rest.interaction_id, self.searches + rest.searches, self.citations + shifted, rest.continuation)


def _summed(a: Usage, b: Usage) -> Usage:
    return {k: a.get(k, 0) + b.get(k, 0) if isinstance(b.get(k), int) and isinstance(a.get(k, 0), int) else b.get(k, a.get(k)) for k in a.keys() | b.keys()}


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


def _events(lines: Iterable[bytes]) -> Iterator[Event]:
    # Google writes some errors, the recitation block among them, as bare JSON outside the SSE framing: one line
    # from the Interactions API, a pretty-printed array over several lines from Agent Platform.
    bare = b""
    for raw in lines:
        line = raw.strip()
        if bare or line.startswith((b"{", b"[")):
            bare += line
            try:
                found: object = json.loads(bare)
            except json.JSONDecodeError:
                continue
            bare = b""
            yield from cast(list[Event], found) if isinstance(found, list) else [cast(Event, found)]
        elif line.startswith(b"data:") and (data := line[5:].strip()) and data != b"[DONE]":
            yield json.loads(data)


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
            case {"event_type": "interaction.completed", "interaction": {"status": "requires_continuation", "continuation_token": str(token), "id": str(hop)} as interaction}:
                text, citations = parts.assemble()
                return Reply(text, interaction.get("usage") or {}, interaction_id=hop, searches=searches, citations=citations, continuation=token)
            case {"event_type": "interaction.completed", "interaction": {"status": "incomplete" | "requires_continuation" as status}}:
                raise Truncated(f"interaction {status}")
            case {"event_type": "interaction.completed", "interaction": interaction}:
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


def _read_generate(events: Iterable[Event]) -> Reply:
    # streamGenerateContent has no closing event: the chunk carrying finishReason ends the answer. Grounding
    # supports give UTF-8 byte offsets into the whole answer text.
    parts = _Parts(utf8_offsets=True)
    sources: list[dict[str, Any]] = []
    supports: list[dict[str, Any]] = []
    searches = 0
    usage: Usage = {}
    finish: str | None = None
    token: str | None = None
    for ev in events:
        if "error" in ev:
            raise _failed(ev["error"])
        usage |= ev.get("usageMetadata") or {}
        token = ev.get("continuationToken") or token
        candidates: list[dict[str, Any]] = ev.get("candidates") or []
        for candidate in candidates:
            content: dict[str, Any] = candidate.get("content") or {}
            pieces: list[dict[str, Any]] = content.get("parts") or []
            for part in pieces:
                if isinstance(piece := part.get("text"), str) and not part.get("thought"):
                    parts.add(0, piece)
            grounding: dict[str, Any] = candidate.get("groundingMetadata") or {}
            searches = max(searches, len(grounding.get("webSearchQueries") or []))
            sources = grounding.get("groundingChunks") or sources
            supports = grounding.get("groundingSupports") or supports
            reason: str | None = candidate.get("finishReason")
            finish = reason or finish
    if finish is None:
        raise Retryable("stream ended before finishReason")
    if finish == "MAX_TOKENS" or (finish == "CONTINUATION" and not token):
        raise Truncated(f"finishReason {finish}")
    if finish not in ("STOP", "CONTINUATION"):
        raise Retryable(f"finishReason {finish}")
    for support in supports:
        indices: list[int] = support.get("groundingChunkIndices") or []
        segment: dict[str, Any] = support.get("segment") or {}
        for i in indices:
            if i < len(sources):
                web: dict[str, Any] = sources[i].get("web") or {}
                parts.cite(0, {"url": web.get("uri"), "title": web.get("title")}, segment.get("endIndex"))
    text, citations = parts.assemble()
    return Reply(text, usage, searches=searches, citations=citations, continuation=token if finish == "CONTINUATION" else None)


def _google_auth(entry: Entry) -> dict[str, str]:
    if credentials_file := entry.get("credentials_file"):
        return {"authorization": f"Bearer {access_token(entry, credentials_file)}"}
    return {"x-goog-api-key": entry.get("api_key", "")}


def _wire(entry: Entry) -> tuple[str, dict[str, str], StreamReader]:
    # reader() let an entry without a key through only with a credentials file, which load() allows only for Google.
    base, key = entry["base_url"].rstrip("/"), entry.get("api_key", "")
    match entry["protocol"]:
        case "openai-responses":
            return f"{base}/responses", {"authorization": f"Bearer {key}"}, _read_responses
        case "gemini-interactions":
            return f"{base}/interactions", _google_auth(entry), _read_interactions
        case "gemini-generate":
            return f"{base}/publishers/google/models/{entry['model']}:streamGenerateContent?alt=sse", _google_auth(entry), _read_generate
        case "anthropic":
            return f"{base}/messages", {"x-api-key": key, "anthropic-version": "2023-06-01"}, _read_anthropic


def _post(entry: Entry, url: str, headers: dict[str, str], body: Body, timeout: float) -> http.client.HTTPResponse:
    request = urllib.request.Request(url, json.dumps(body).encode(), headers | {"content-type": "application/json"})
    return opener(entry).open(request, timeout=timeout)


def _exchange(entry: Entry, body: Body, timeout: float) -> Reply:
    try:
        url, headers, read = _wire(entry)
        with _post(entry, url, headers, body, timeout) as response:
            return read(_events(response))
    except urllib.error.HTTPError as e:
        with e:
            detail = f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:500]}"
        raise (Retryable(detail) if e.code in RETRY_STATUSES else RuntimeError(detail)) from None
    except (OSError, http.client.HTTPException) as e:
        raise Retryable(str(e)) from None


def _resumed(entry: Entry, body: Body, reply: Reply, token: str) -> Body:
    """The request that decodes on from where reply stopped, as Google's SDKs build it: a stored interaction is
    resumed by its id without the input, and anything unstored is sent again with the token."""
    if entry["protocol"] == "gemini-generate":
        return body | {"continuationToken": token}
    if body.get("store") is not False and reply.interaction_id:
        return {k: v for k, v in body.items() if k != "input"} | {"previous_interaction_id": reply.interaction_id, "continuation_token": token}
    return body | {"continuation_token": token}


def stream(entry: Entry, body: Body, timeout: float = 1800) -> Reply:
    """One answer; Google stops a long answer at the per-request decode limit and hands back a token to go on with."""
    reply = _exchange(entry, body, timeout)
    while (token := reply.continuation) is not None:
        # An interaction's usage counts every hop so far; generateContent reports each hop on its own.
        reply = reply.followed_by(_exchange(entry, _resumed(entry, body, reply, token), timeout), entry["protocol"] == "gemini-interactions")
    return reply


def joined(segments: Iterable[Segment]) -> str:
    return "".join(text for text, _ in segments)


# The largest max_output_tokens Google accepts for Gemini 4; beyond its per-request decode limit an answer goes on
# by continuation, so a long think does not end the answer.
GEMINI_MAX_OUTPUT = 1_048_576


def generate_config(entry: Entry, effort: str | None) -> Body:
    """Thought summaries are asked for only to keep bytes flowing: without them Google sends nothing while the
    model thinks, and a long think ends with the connection closed before any response."""
    thinking = {"includeThoughts": True} | ({"thinkingLevel": effort} if effort else {})
    return {"thinkingConfig": thinking, "maxOutputTokens": entry.get("max_tokens", GEMINI_MAX_OUTPUT)}


def interactions_config(entry: Entry, effort: str | None) -> Body:
    return {"max_output_tokens": entry.get("max_tokens", GEMINI_MAX_OUTPUT)} | ({"thinking_level": effort} if effort else {})


def one_turn_body(entry: Entry, segments: list[Segment], effort: str | None) -> Body:
    """A body with segments as one user turn; cached marks the end of a prefix later calls reread (Anthropic only)."""
    model = entry["model"]
    match entry["protocol"]:
        case "anthropic":
            ttl = entry.get("cache_ttl")
            marker = {"type": "ephemeral"} | ({"ttl": "1h"} if ttl == "1h" else {})
            blocks = [{"type": "text", "text": text} | ({"cache_control": marker} if cached and ttl else {}) for text, cached in segments]
            body: Body = {"model": model, "max_tokens": entry.get("max_tokens", 64000), "stream": True, "messages": [{"role": "user", "content": blocks}]}
            if effort:
                body |= {"thinking": {"type": "adaptive"}, "output_config": {"effort": effort}}
        case "openai-responses":
            body = {"model": model, "input": joined(segments), "stream": True}
            if effort:
                body["reasoning"] = {"effort": effort}
        case "gemini-interactions":
            body = {"model": model, "input": joined(segments), "store": False, "stream": True, "generation_config": interactions_config(entry, effort)}
        case "gemini-generate":
            # The model is in the URL; Google caches a repeated prefix implicitly.
            body = {"contents": [{"role": "user", "parts": [{"text": joined(segments)}]}], "generationConfig": generate_config(entry, effort)}
    return body


def call(entry: Entry, segments: list[Segment], effort: str | None, timeout: float = 1800) -> Reply:
    """effort None leaves the thinking settings out, so the model runs at its defaults."""
    return stream(entry, one_turn_body(entry, segments, effort), timeout)
