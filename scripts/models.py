"""Calls to reader models over three wire protocols, streamed so that relay gateways do not cut long
generations: a relay may close a request that has sent no bytes for a couple of minutes, and a model that
thinks for longer sends none until it starts answering when the request is not streamed.

call(entry, segments, effort) returns (text, usage, refusal). segments are (text, cached) pairs; cached marks
the end of a prefix that later calls of the same run reread, which only the Anthropic protocol can act on.
refusal is None, or the category Anthropic's classifier gave when it declined the request.
"""
import json
import urllib.request

import endpoints


def _post(entry, url, headers, body, timeout):
    req = urllib.request.Request(url, json.dumps(body).encode(), {**headers, "content-type": "application/json"})
    return endpoints.opener(entry).open(req, timeout=timeout)


def _events(response):
    # Server-sent events: one JSON object per "data:" line; blank lines and "event:" lines are framing.
    for raw in response:
        line = raw.strip()
        if line.startswith(b"data:"):
            payload = line[5:].strip()
            if payload and payload != b"[DONE]":
                yield json.loads(payload)


def joined(segments):
    return "".join(text for text, _ in segments)


def _responses(entry, segments, effort, timeout):
    url = entry["base_url"].rstrip("/") + "/responses"
    body = {"model": entry["model"], "input": joined(segments), "reasoning": {"effort": effort}, "stream": True}
    text, usage = [], {}
    with _post(entry, url, {"authorization": f"Bearer {entry['api_key']}"}, body, timeout) as r:
        for ev in _events(r):
            kind = ev.get("type")
            if kind == "response.output_text.delta":
                text.append(ev.get("delta", ""))
            elif kind in ("response.completed", "response.incomplete"):
                usage = ev["response"].get("usage") or {}
            elif kind in ("response.failed", "error"):
                raise RuntimeError(json.dumps(ev.get("response", ev).get("error", ev), ensure_ascii=False))
    return "".join(text), usage, False


def _interactions(entry, segments, effort, timeout):
    url = entry["base_url"].rstrip("/") + "/interactions"
    body = {"model": entry["model"], "input": joined(segments), "generation_config": {"thinking_level": effort},
            "store": False, "stream": True}
    text, usage = [], {}
    with _post(entry, url, {"x-goog-api-key": entry["api_key"]}, body, timeout) as r:
        for ev in _events(r):
            kind = ev.get("event_type")
            if kind == "step.delta" and (ev.get("delta") or {}).get("type") == "text":
                text.append(ev["delta"].get("text", ""))
            elif kind == "interaction.completed":
                usage = (ev.get("interaction") or {}).get("usage") or {}
            elif kind == "error" or (ev.get("error") and not kind):
                raise RuntimeError(json.dumps(ev.get("error", ev), ensure_ascii=False))
    return "".join(text), usage, False


def _anthropic(entry, segments, effort, timeout, configured=True):
    cache = entry.get("cache_ttl")
    marker = {"type": "ephemeral", **({"ttl": "1h"} if cache == "1h" else {})} if cache in ("5m", "1h") else None
    blocks = [{"type": "text", "text": text, **({"cache_control": marker} if cached and marker else {})} for text, cached in segments]
    url = entry["base_url"].rstrip("/") + "/messages"
    body = {"model": entry["model"], "max_tokens": entry.get("max_tokens", 64000), "stream": True,
            "messages": [{"role": "user", "content": blocks}]}
    if configured:
        body |= {"thinking": {"type": "adaptive"}, "output_config": {"effort": effort}}
    text, usage, stop, details = [], {}, None, None
    with _post(entry, url, {"x-api-key": entry["api_key"], "anthropic-version": "2023-06-01"}, body, timeout) as r:
        for ev in _events(r):
            kind = ev.get("type")
            if kind == "content_block_delta" and ev["delta"].get("type") == "text_delta":
                text.append(ev["delta"].get("text", ""))
            elif kind == "message_start":
                usage |= ev["message"].get("usage") or {}
            elif kind == "message_delta":
                usage |= ev.get("usage") or {}
                delta = ev.get("delta") or {}
                stop = delta.get("stop_reason") or stop
                details = delta.get("stop_details") or ev.get("stop_details") or details
            elif kind == "error":
                raise RuntimeError(json.dumps(ev.get("error", ev), ensure_ascii=False))
    refusal = ((details or {}).get("category") or "unnamed") if stop == "refusal" else None
    return "".join(text), usage, refusal


CALLS = {"openai-responses": _responses, "gemini-interactions": _interactions, "anthropic": _anthropic}


def call(entry, segments, effort, timeout=1800):
    return CALLS[entry["protocol"]](entry, segments, effort, timeout)


def call_at_defaults(entry, segments, timeout=1800):
    # Without the thinking and effort fields the model runs at its own defaults; it may still think.
    return _anthropic(entry, segments, None, timeout, configured=False)
