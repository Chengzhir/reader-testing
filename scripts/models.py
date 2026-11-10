"""Streamed calls to reader models over three wire protocols. Streaming keeps relay gateways from closing a
request that sends no bytes for a couple of minutes, which a long-thinking model does when not streamed."""
import http.client
import json
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from endpoints import Entry, WireProtocol, opener

type Event = dict[str, Any]
type Usage = dict[str, Any]
type Body = dict[str, Any]
type Segment = tuple[str, bool]
type StreamReader = Callable[[Iterable[Event]], Reply]

RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504, 529})


class Retryable(Exception):
    """The exchange failed in a way the same request can get past: the connection, a gateway, a cut stream."""


@dataclass(frozen=True, slots=True)
class Reply:
    text: str
    usage: Usage
    refusal: str | None = None
    interaction_id: str | None = None
    searches: int = 0


def _events(lines: Iterable[bytes]) -> Iterator[Event]:
    # Google writes some errors, the recitation block among them, as a bare JSON line outside the SSE framing.
    for raw in lines:
        line = raw.strip()
        if line.startswith(b"data:"):
            line = line[5:].strip()
        elif not line.startswith(b"{"):
            continue
        if line and line != b"[DONE]":
            yield json.loads(line)


def _failed(error: object) -> Retryable:
    return Retryable(json.dumps(error, ensure_ascii=False))


def _read_responses(events: Iterable[Event]) -> Reply:
    text: list[str] = []
    for ev in events:
        match ev:
            case {"type": "response.output_text.delta", "delta": str(piece)}:
                text.append(piece)
            case {"type": "response.completed" | "response.incomplete", "response": response}:
                return Reply("".join(text), response.get("usage") or {})
            case {"type": "response.failed", "response": response}:
                raise _failed(response.get("error"))
            case {"type": "error"}:
                raise _failed(ev)
            case _:
                pass
    raise Retryable("stream ended before response.completed")


def _read_interactions(events: Iterable[Event]) -> Reply:
    text: list[str] = []
    interaction_id: str | None = None
    searches = 0
    for ev in events:
        match ev:
            case {"event_type": "interaction.created", "interaction": {"id": str(created)}}:
                interaction_id = created
            case {"event_type": "step.start", "step": {"type": "google_search_call"}}:
                searches += 1
            case {"event_type": "step.delta", "delta": {"type": "text", "text": str(piece)}}:
                text.append(piece)
            case {"event_type": "interaction.completed", "interaction": {"status": "failed" | "cancelled" as status}}:
                raise Retryable(f"interaction {status}")
            case {"event_type": "interaction.completed", "interaction": interaction}:
                return Reply("".join(text), interaction.get("usage") or {}, interaction_id=interaction.get("id", interaction_id), searches=searches)
            case {"event_type": "error"} | {"error": _}:
                raise _failed(ev.get("error", ev))
            case _:
                pass
    raise Retryable("stream ended before interaction.completed")


def _read_anthropic(events: Iterable[Event]) -> Reply:
    text: list[str] = []
    usage: Usage = {}
    stop: str | None = None
    details: dict[str, Any] | None = None
    for ev in events:
        match ev:
            case {"type": "content_block_delta", "delta": {"type": "text_delta", "text": str(piece)}}:
                text.append(piece)
            case {"type": "message_start", "message": message}:
                usage |= message.get("usage") or {}
            case {"type": "message_delta", "delta": delta}:
                usage |= ev.get("usage") or {}
                stop = delta.get("stop_reason") or stop
                details = delta.get("stop_details") or ev.get("stop_details") or details
            case {"type": "message_stop"}:
                refusal = ((details or {}).get("category") or "unnamed") if stop == "refusal" else None
                return Reply("".join(text), usage, refusal)
            case {"type": "error"}:
                raise _failed(ev.get("error", ev))
            case _:
                pass
    raise Retryable("stream ended before message_stop")


def _wire(protocol: WireProtocol, key: str) -> tuple[str, dict[str, str], StreamReader]:
    match protocol:
        case "openai-responses":
            return "/responses", {"authorization": f"Bearer {key}"}, _read_responses
        case "gemini-interactions":
            return "/interactions", {"x-goog-api-key": key}, _read_interactions
        case "anthropic":
            return "/messages", {"x-api-key": key, "anthropic-version": "2023-06-01"}, _read_anthropic


def _post(entry: Entry, url: str, headers: dict[str, str], body: Body, timeout: float) -> http.client.HTTPResponse:
    request = urllib.request.Request(url, json.dumps(body).encode(), headers | {"content-type": "application/json"})
    return opener(entry).open(request, timeout=timeout)


def stream(entry: Entry, body: Body, timeout: float = 1800) -> Reply:
    path, headers, read = _wire(entry["protocol"], entry["api_key"])
    try:
        with _post(entry, entry["base_url"].rstrip("/") + path, headers, body, timeout) as response:
            return read(_events(response))
    except urllib.error.HTTPError as e:
        with e:
            detail = f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:500]}"
        raise (Retryable(detail) if e.code in RETRY_STATUSES else RuntimeError(detail)) from None
    except (OSError, http.client.HTTPException) as e:
        raise Retryable(str(e)) from None


def joined(segments: Iterable[Segment]) -> str:
    return "".join(text for text, _ in segments)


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
            body = {"model": model, "input": joined(segments), "store": False, "stream": True}
            if effort:
                body["generation_config"] = {"thinking_level": effort}
    return body


def call(entry: Entry, segments: list[Segment], effort: str | None, timeout: float = 1800) -> Reply:
    """effort None leaves the thinking settings out, so the model runs at its defaults."""
    return stream(entry, one_turn_body(entry, segments, effort), timeout)
