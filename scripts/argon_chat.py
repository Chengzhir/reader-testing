#!/usr/bin/env python3
"""Multi-turn chat with a reader model for consultation and follow-up questions.

usage: python argon_chat.py [--reader NAME] [--config PATH] [--effort high|medium|low] [--no-search]
                            <conversation-name> <message.md> [image ...]

The reader comes from the reader-testing config (see endpoints.py); by default the one named "argon".
History lives in conv_<name>.json in the current directory and the reply in reply_<name>_<n>.md.

With the gemini-interactions protocol the conversation is kept on Google's side: each turn sends only
the new message and the id of the previous interaction (store: true), so Google replays its own thought
signatures and history; Google Search is offered unless --no-search. With openai-responses or anthropic the
whole history is sent every turn, with the earlier replies as plain text.

Each image is copied once, under a name made from its content, into argon_images/ in the current
directory, and every later turn re-sends that copy, so a turn keeps showing the model what it saw even if
the original file changes.
"""
import argparse, base64, hashlib, json, mimetypes, shutil, sys, time
from pathlib import Path

import endpoints
import models


def snapshot(path, store):
    data = Path(path).read_bytes()
    target = store / (hashlib.sha256(data).hexdigest()[:16] + Path(path).suffix.lower())
    if not target.exists():
        store.mkdir(exist_ok=True)
        shutil.copyfile(path, target)
    return str(target.resolve())


def image_part(path, protocol):
    mime = mimetypes.guess_type(path)[0] or "image/png"
    data = base64.b64encode(Path(path).read_bytes()).decode()
    if protocol == "gemini-interactions":
        return {"type": "image", "mime_type": mime, "data": data}
    if protocol == "anthropic":
        return {"type": "image", "source": {"type": "base64", "media_type": mime, "data": data}}
    return {"type": "input_image", "image_url": f"data:{mime};base64,{data}"}


def text_part(text, protocol, role="user"):
    if protocol == "openai-responses":
        return {"type": "output_text" if role == "assistant" else "input_text", "text": text}
    return {"type": "text", "text": text}


def interactions_body(entry, conv, effort, search):
    def content(m):
        return [text_part(m["text"], entry["protocol"])] + [image_part(p, entry["protocol"]) for p in m.get("images", [])]
    previous = next((m.get("interaction_id") for m in reversed(conv[:-1]) if m["role"] == "assistant"), None)
    if previous or len(conv) == 1:
        payload = content(conv[-1])
    else:
        # A conversation begun without a stored interaction (an older conv file) is sent whole, as steps.
        payload = [{"type": "model_output" if m["role"] == "assistant" else "user_input", "content": content(m)} for m in conv]
    body = {"model": entry["model"], "input": payload, "generation_config": {"thinking_level": effort},
            "store": True, "stream": True}
    if previous:
        body["previous_interaction_id"] = previous
    if search:
        body["tools"] = [{"type": "google_search"}]
    return body


def history_body(entry, conv, effort):
    protocol = entry["protocol"]
    messages = []
    for m in conv:
        role = "assistant" if m["role"] == "assistant" else "user"
        content = [text_part(m["text"], protocol, role)] + [image_part(p, protocol) for p in m.get("images", [])]
        messages.append({"role": role, "content": content})
    if protocol == "anthropic":
        return {"model": entry["model"], "max_tokens": entry.get("max_tokens", 64000), "stream": True,
                "thinking": {"type": "adaptive"}, "output_config": {"effort": effort}, "messages": messages}
    return {"model": entry["model"], "input": [{"type": "message", **m} for m in messages],
            "reasoning": {"effort": effort}, "stream": True}


def send(entry, body):
    protocol = entry["protocol"]
    path = {"gemini-interactions": "/interactions", "openai-responses": "/responses", "anthropic": "/messages"}[protocol]
    headers = {"gemini-interactions": {"x-goog-api-key": entry["api_key"]},
               "openai-responses": {"authorization": f"Bearer {entry['api_key']}"},
               "anthropic": {"x-api-key": entry["api_key"], "anthropic-version": "2023-06-01"}}[protocol]
    text, usage, interaction_id, searches = [], {}, None, 0
    with models._post(entry, entry["base_url"].rstrip("/") + path, headers, body, timeout=1800) as r:
        for ev in models._events(r):
            kind = ev.get("event_type") or ev.get("type")
            if kind == "interaction.created":
                interaction_id = ev["interaction"]["id"]
            elif kind == "step.delta" and ev["delta"].get("type") == "text":
                text.append(ev["delta"].get("text", ""))
            elif kind == "step.start" and ev.get("step", {}).get("type") == "google_search_call":
                searches += 1
            elif kind == "interaction.completed":
                usage = ev["interaction"].get("usage") or {}
                interaction_id = ev["interaction"].get("id", interaction_id)
                if ev["interaction"].get("status") in ("failed", "cancelled"):
                    raise RuntimeError(f"interaction {ev['interaction']['status']}")
            elif kind == "response.output_text.delta":
                text.append(ev.get("delta", ""))
            elif kind in ("response.completed", "response.incomplete"):
                usage = ev["response"].get("usage") or {}
            elif kind == "content_block_delta" and ev["delta"].get("type") == "text_delta":
                text.append(ev["delta"].get("text", ""))
            elif kind in ("message_start", "message_delta"):
                usage |= (ev.get("message") or {}).get("usage") or ev.get("usage") or {}
            elif kind in ("error", "response.failed"):
                raise RuntimeError(json.dumps(ev.get("error") or ev.get("response", {}).get("error") or ev, ensure_ascii=False))
    return "".join(text), usage, interaction_id, searches


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Multi-turn chat with a reader model.")
    ap.add_argument("--reader", default="argon"); ap.add_argument("--config")
    ap.add_argument("--effort", default="high", choices=["high", "medium", "low"])
    ap.add_argument("--no-search", dest="search", action="store_false", help="do not offer Google Search")
    ap.add_argument("name"); ap.add_argument("message"); ap.add_argument("images", nargs="*")
    a = ap.parse_args()
    entry = endpoints.reader(endpoints.load(a.config)[1], a.reader)
    here = Path.cwd()
    conv_path = here / f"conv_{a.name}.json"
    conv = json.loads(conv_path.read_text(encoding="utf-8")) if conv_path.exists() else []
    conv.append({"role": "user", "text": Path(a.message).read_text(encoding="utf-8"),
                 "images": [snapshot(i, here / "argon_images") for i in a.images]})
    if entry["protocol"] == "gemini-interactions":
        body = interactions_body(entry, conv, a.effort, a.search)
    else:
        body = history_body(entry, conv, a.effort)
    t0 = time.time()
    try:
        reply, usage, interaction_id, searches = send(entry, body)
    except Exception as e:
        sys.exit(f"{a.reader} request failed: {e}")
    conv.append({"role": "assistant", "text": reply, **({"interaction_id": interaction_id} if interaction_id else {})})
    conv_path.write_text(json.dumps(conv, ensure_ascii=False, indent=1), encoding="utf-8")
    n = sum(1 for m in conv if m["role"] == "assistant")
    out = here / f"reply_{a.name}_{n}.md"
    out.write_text(reply, encoding="utf-8")
    flat = {k: v for k, v in usage.items() if isinstance(v, (int, float))}
    print(f"[elapsed={time.time() - t0:.0f}s saved={out.name} searches={searches} usage={flat}]\n")
    print(reply)


if __name__ == "__main__":
    main()

