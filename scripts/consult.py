#!/usr/bin/env python3
"""Consult a model from the reader-testing config in a conversation kept on disk.

usage: python consult.py ask   [options] <conversation> <message.md> [image ...]
       python consult.py style [options] [--rules PATH] [--context PATH] <conversation> <text.md>
options: --reader NAME --model MODEL --config PATH --effort LEVEL --no-search --system PATH

History lives in conv_<conversation>.json in the current directory, each reply in reply_<conversation>_<n>.md
with the sources the model cited listed at its end. With the gemini-interactions protocol the history is kept on
Google's side (store: true, previous_interaction_id), so Google replays its own thought signatures; the other
protocols get the whole history every turn, earlier replies as plain text. Images are sent from content-named
copies in consult_images/, so a later turn shows the model what it saw even if the original file changes.
"""
import argparse
import base64
import hashlib
import json
import mimetypes
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict

import endpoints
import models
from endpoints import Entry, WireProtocol

RULES = Path(__file__).resolve().parent.parent / "rules"
REDIRECT_TIMEOUT = 10
STYLE_REQUEST = """请按下面的写作规则审读一篇文字的语体与句子组织。

按问题在待审文字里出现的顺序逐处列出，每处写明四项：原句片段，照录；违反的规则，照录规则里相应的句子；具体问题，即读者可能读出的另一种所指或关系、缺少的成分，或者与原始材料不符的蕴含；替换写法，写出改好的整句。替换写法不改变原意，不增加原文没有的内容，也不引入没有公共定义的新词。只审语体与句子组织，不评价内容、观点与方案；没有问题的句子不提，也不写总体评价。

=== 写作规则 ===
{rules}
{context}
=== 待审文字 ===
{text}"""
CONTEXT = "\n=== 写作背景 ===\n{}\n"


class Message(TypedDict):
    role: Literal["system", "user", "assistant"]
    text: str
    images: NotRequired[list[str]]
    model: NotRequired[str]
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
        case "gemini-generate":
            return {"inlineData": {"mimeType": mime, "data": data}}
        case "anthropic":
            return {"type": "image", "source": {"type": "base64", "media_type": mime, "data": data}}
        case "openai-responses":
            return {"type": "input_image", "image_url": f"data:{mime};base64,{data}"}


def content(message: Message, protocol: WireProtocol) -> list[Part]:
    match protocol:
        case "openai-responses":
            text = {"type": "output_text" if message["role"] == "assistant" else "input_text", "text": message["text"]}
        case "gemini-generate":
            text = {"text": message["text"]}
        case _:
            text = {"type": "text", "text": message["text"]}
    return [text, *(image_part(p, protocol) for p in message.get("images", []))]


def search_tools(protocol: WireProtocol) -> list[Part]:
    match protocol:
        case "gemini-interactions":
            return [{"type": "google_search"}]
        case "gemini-generate":
            return [{"googleSearch": {}}]
        case "openai-responses":
            return [{"type": "web_search"}]
        case "anthropic":
            return [{"type": "web_search_20250305", "name": "web_search", "max_uses": 5}]


def split(conv: list[Message]) -> tuple[str | None, list[Message]]:
    """The system instruction, fixed when the conversation was created, and the turns."""
    return next((m["text"] for m in conv if m["role"] == "system"), None), [m for m in conv if m["role"] != "system"]


def interactions_body(entry: Entry, conv: list[Message], effort: str | None, search: bool) -> models.Body:
    protocol = entry["protocol"]
    system, turns = split(conv)
    last = next((m for m in reversed(turns[:-1]) if m["role"] == "assistant"), None)
    # A stored interaction is continued only by the model that answered it. After a change of model, or without a
    # stored interaction (an older conv file), the conversation is sent whole; Agent Platform reads an input array
    # only as steps, where the Developer API also takes bare content.
    previous = last.get("interaction_id") if last and last.get("model") == entry["model"] else None
    sent = turns[-1:] if previous else turns
    payload = [{"type": "model_output" if m["role"] == "assistant" else "user_input", "content": content(m, protocol)} for m in sent]
    body: models.Body = {"model": entry["model"], "input": payload, "store": True, "stream": True,
                         "generation_config": models.interactions_config(entry, effort)}
    # Google does not carry the system instruction over from the previous interaction.
    if system:
        body["system_instruction"] = system
    if previous:
        body["previous_interaction_id"] = previous
    if search:
        body["tools"] = search_tools(protocol)
    return body


def history_body(entry: Entry, conv: list[Message], effort: str | None, search: bool) -> models.Body:
    protocol = entry["protocol"]
    system, turns = split(conv)
    match protocol:
        case "gemini-generate":
            body: models.Body = {"contents": [{"role": "model" if m["role"] == "assistant" else "user", "parts": content(m, protocol)} for m in turns],
                                 "generationConfig": models.generate_config(entry, effort)}
            if system:
                body["systemInstruction"] = {"parts": [{"text": system}]}
        case "anthropic":
            messages = [{"role": m["role"], "content": content(m, protocol)} for m in turns]
            body = {"model": entry["model"], "max_tokens": entry.get("max_tokens", 64000), "stream": True, "messages": messages}
            if system:
                body["system"] = system
            if effort:
                body |= {"thinking": {"type": "adaptive"}, "output_config": {"effort": effort}}
        case _:
            messages = [{"role": m["role"], "content": content(m, protocol)} for m in turns]
            body = {"model": entry["model"], "input": [{"type": "message", **m} for m in messages], "stream": True}
            if system:
                body["instructions"] = system
            if effort:
                body["reasoning"] = {"effort": effort}
    if search:
        body["tools"] = search_tools(protocol)
    return body


def style_request(rules: str, text: str, context: str | None) -> str:
    return STYLE_REQUEST.format(rules=rules.strip(), text=text.strip(), context=CONTEXT.format(context.strip()) if context else "")


class _Stay(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def _target(entry: Entry, url: str) -> str:
    try:
        with endpoints.opener(entry, _Stay()).open(url, timeout=REDIRECT_TIMEOUT):
            return url
    except urllib.error.HTTPError as e:
        with e:
            location = e.headers.get("location")
        return urllib.parse.urljoin(url, location) if 300 <= e.code < 400 and location else url
    except OSError:
        return url


def resolve(entry: Entry, citations: Iterable[models.Citation]) -> dict[str, str]:
    """Google's citation links are short-lived redirects; map each to the page it points at."""
    links = list(dict.fromkeys(c.url for c in citations if "/grounding-api-redirect/" in c.url))
    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(zip(links, pool.map(partial(_target, entry), links)))


def with_sources(text: str, citations: Iterable[models.Citation], targets: dict[str, str]) -> str:
    """Marks [n] after each cited passage and lists the sources, numbered by first citation."""
    numbers: dict[str, int] = {}
    titles: dict[str, str] = {}
    marks: dict[int, set[int]] = {}
    for c in citations:
        url = targets.get(c.url, c.url)
        marks.setdefault(c.end, set()).add(numbers.setdefault(url, len(numbers) + 1))
        titles.setdefault(url, c.title)
    if not numbers:
        return text
    for end in sorted(marks, reverse=True):
        text = f"{text[:end]}[{','.join(map(str, sorted(marks[end])))}]{text[end:]}"
    sources = "\n".join(f"{n}. {titles[url]} {url}" for url, n in numbers.items())
    return f"{text}\n\n来源：\n{sources}\n"


def main() -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--reader", default="gemini", help="配置文件里的读者名，默认为 gemini")
    common.add_argument("--model", help="换用这个读者接口上的另一个模型（如 gemini-4-argon）；不指定时用配置里的 model")
    common.add_argument("--config", help="配置文件路径")
    common.add_argument("--effort", help="推理强度；不指定时取该读者的 chat_effort，未设置再取 effort；default 表示不传思考参数")
    common.add_argument("--no-search", dest="search", action="store_false", help="不提供联网搜索")
    common.add_argument("--system", default=str(RULES / "consult.md"), help="系统指令文件，none 表示不设；只在创建对话时读取")
    ap = argparse.ArgumentParser(description="与配置文件里的一个模型对话：征询意见，或请它按写作规则审读文字。")
    commands = ap.add_subparsers(dest="command", required=True)
    ask = commands.add_parser("ask", parents=[common], help="发送一条消息：对话不存在时创建，存在时接着对话")
    ask.add_argument("name"); ask.add_argument("message"); ask.add_argument("images", nargs="*")
    style = commands.add_parser("style", parents=[common], help="创建一个对话，请模型按写作规则审读一篇文字；之后用 ask 接着讨论")
    style.add_argument("--rules", default=str(RULES / "style.md"), help="写作规则文件，默认为技能自带的 rules/style.md")
    style.add_argument("--context", help="写作背景文件：作者、读者、用途，以及文中转述的原始材料")
    style.add_argument("name"); style.add_argument("text")
    a = ap.parse_args()
    entry = endpoints.reader(endpoints.load(a.config), a.reader, a.model)
    effort: str | None = None if a.effort == "default" else a.effort or entry.get("chat_effort") or entry.get("effort")
    here = Path.cwd()
    conv_path = here / f"conv_{a.name}.json"
    conv: list[Message] = json.loads(conv_path.read_text()) if conv_path.exists() else []
    if a.command == "style":
        if conv:
            sys.exit(f"对话 {a.name} 已存在。文风审读要创建一个新对话；要接着讨论，用 ask。")
        message: Message = {"role": "user", "text": style_request(Path(a.rules).read_text(), Path(a.text).read_text(), a.context and Path(a.context).read_text())}
    else:
        message = {"role": "user", "text": Path(a.message).read_text(), "images": [snapshot(i, here / "consult_images") for i in a.images]}
    if not conv and a.system != "none":
        conv.append({"role": "system", "text": Path(a.system).read_text()})
    conv.append(message)
    body = interactions_body(entry, conv, effort, a.search) if entry["protocol"] == "gemini-interactions" else history_body(entry, conv, effort, a.search)
    started = time.time()
    try:
        reply = models.stream(entry, body)
    except (models.Retryable, RuntimeError) as e:
        sys.exit(f"{a.reader}（{entry['model']}）的请求失败：{e}")
    if reply.refusal:
        sys.exit(f"{a.reader}（{entry['model']}）的回答被 Anthropic 的安全分类器拒答，类别为 {reply.refusal}，这一轮没有保存。"
                 "可以加 --effort default 去掉思考参数后重发，或者换用其他公司的模型。")
    answer: Message = {"role": "assistant", "text": reply.text, "model": entry["model"]}
    if reply.interaction_id:
        answer["interaction_id"] = reply.interaction_id
    conv.append(answer)
    conv_path.write_text(json.dumps(conv, ensure_ascii=False, indent=1))
    out = here / f"reply_{a.name}_{sum(m['role'] == 'assistant' for m in conv)}.md"
    out.write_text(with_sources(reply.text, reply.citations, resolve(entry, reply.citations)))
    flat = {k: v for k, v in reply.usage.items() if isinstance(v, (int, float))}
    print(f"[elapsed={time.time() - started:.0f}s saved={out.name} effort={effort or 'default'} searches={reply.searches} usage={flat}]\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
