#!/usr/bin/env python3
"""Multi-turn chat with a reader model for consultation and follow-up questions.

usage: python argon_chat.py [--reader NAME] [--config PATH] [--effort LEVEL] [--no-search]
                            <conversation-name> <message.md> [image ...]

The reader comes from the reader-testing config (see endpoints.py); by default the one named "argon". The
effort is --effort, else the entry's chat_effort, else its effort.
History lives in conv_<name>.json in the current directory and the reply in reply_<name>_<n>.md.

With the gemini-interactions protocol the conversation is kept on Google's side: each turn sends only
the new message and the id of the previous interaction (store: true), so Google replays its own thought
signatures and history; Google Search is offered unless --no-search. With openai-responses or anthropic the
whole history is sent every turn, with the earlier replies as plain text.

Each image is copied once, under a name made from its content, into argon_images/ in the current
directory, and every later turn re-sends that copy, so a turn keeps showing the model what it saw even if
the original file changes.
"""
import argparse
import base64
import hashlib
import json
import mimetypes
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict

import endpoints
import models
from endpoints import Entry, WireProtocol


class Message(TypedDict):
    role: Literal["user", "assistant"]
    text: str
    images: NotRequired[list[str]]
    interaction_id: NotRequired[str]


type Part = dict[str, Any]


def snapshot(path: str | Path, store: Path) -> str:
    data = Path(path).read_bytes()
    target = store / (hashlib.sha256(data).hexdigest()[:16] + Path(path).suffix.lower())
    if not target.exists():
        store.mkdir(exist_ok=True)
        shutil.copyfile(path, target)
    return str(target.resolve())


def image_part(path: str, protocol: WireProtocol) -> Part:
    mime = mimetypes.guess_type(path)[0] or "image/png"
    data = base64.b64encode(Path(path).read_bytes()).decode()
    match protocol:
        case "gemini-interactions":
            return {"type": "image", "mime_type": mime, "data": data}
        case "anthropic":
            return {"type": "image", "source": {"type": "base64", "media_type": mime, "data": data}}
        case "openai-responses":
            return {"type": "input_image", "image_url": f"data:{mime};base64,{data}"}


def content(message: Message, protocol: WireProtocol) -> list[Part]:
    if protocol == "openai-responses":
        text = {"type": "output_text" if message["role"] == "assistant" else "input_text", "text": message["text"]}
    else:
        text = {"type": "text", "text": message["text"]}
    return [text, *(image_part(p, protocol) for p in message.get("images", []))]


def interactions_body(entry: Entry, conv: list[Message], effort: str | None, search: bool) -> models.Body:
    protocol = entry["protocol"]
    previous = next((m.get("interaction_id") for m in reversed(conv[:-1]) if m["role"] == "assistant"), None)
    if previous or len(conv) == 1:
        payload = content(conv[-1], protocol)
    else:
        # A conversation begun without a stored interaction (an older conv file) is sent whole, as steps.
        payload = [{"type": "model_output" if m["role"] == "assistant" else "user_input", "content": content(m, protocol)} for m in conv]
    body: models.Body = {"model": entry["model"], "input": payload, "store": True, "stream": True}
    if effort:
        body["generation_config"] = {"thinking_level": effort}
    if previous:
        body["previous_interaction_id"] = previous
    if search:
        body["tools"] = [{"type": "google_search"}]
    return body


def history_body(entry: Entry, conv: list[Message], effort: str | None) -> models.Body:
    messages = [{"role": m["role"], "content": content(m, entry["protocol"])} for m in conv]
    if entry["protocol"] == "anthropic":
        body: models.Body = {"model": entry["model"], "max_tokens": entry.get("max_tokens", 64000), "stream": True, "messages": messages}
        if effort:
            body |= {"thinking": {"type": "adaptive"}, "output_config": {"effort": effort}}
        return body
    body = {"model": entry["model"], "input": [{"type": "message", **m} for m in messages], "stream": True}
    if effort:
        body["reasoning"] = {"effort": effort}
    return body


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-turn chat with a reader model.")
    ap.add_argument("--reader", default="argon"); ap.add_argument("--config")
    ap.add_argument("--effort", help="thinking level in the protocol's terms (low, medium, high, xhigh, max); default leaves the thinking settings out")
    ap.add_argument("--no-search", dest="search", action="store_false", help="do not offer Google Search")
    ap.add_argument("name"); ap.add_argument("message"); ap.add_argument("images", nargs="*")
    a = ap.parse_args()
    entry = endpoints.reader(endpoints.load(a.config), a.reader)
    effort: str | None = None if a.effort == "default" else a.effort or entry.get("chat_effort") or entry.get("effort")
    here = Path.cwd()
    conv_path = here / f"conv_{a.name}.json"
    conv: list[Message] = json.loads(conv_path.read_text()) if conv_path.exists() else []
    conv.append({"role": "user", "text": Path(a.message).read_text(), "images": [snapshot(i, here / "argon_images") for i in a.images]})
    if entry["protocol"] == "gemini-interactions":
        body = interactions_body(entry, conv, effort, a.search)
    else:
        body = history_body(entry, conv, effort)
    started = time.time()
    try:
        reply = models.stream(entry, body)
    except (models.Retryable, RuntimeError) as e:
        sys.exit(f"{a.reader} request failed: {e}")
    if reply.refusal:
        sys.exit(f"{a.reader}: declined by Anthropic's classifier ({reply.refusal}); the turn was not saved. "
                 "Options: resend with --effort default, or ask a reader of another model family.")
    answer: Message = {"role": "assistant", "text": reply.text}
    if reply.interaction_id:
        answer["interaction_id"] = reply.interaction_id
    conv.append(answer)
    conv_path.write_text(json.dumps(conv, ensure_ascii=False, indent=1))
    out = here / f"reply_{a.name}_{sum(m['role'] == 'assistant' for m in conv)}.md"
    out.write_text(reply.text)
    flat = {k: v for k, v in reply.usage.items() if isinstance(v, (int, float))}
    print(f"[elapsed={time.time() - started:.0f}s saved={out.name} effort={effort or 'default'} searches={reply.searches} usage={flat}]\n")
    print(reply.text)


if __name__ == "__main__":
    main()
