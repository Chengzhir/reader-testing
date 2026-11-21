#!/usr/bin/env python3
# /// script
# requires-python = ">=3.15"
# dependencies = ["anthropic>=2.12", "openai>=3.57", "google-genai>=3.6", "httpx2>=2.16", "google-auth>=2.63"]
# ///
"""Consult a model from the reader-testing config in a conversation kept on disk.

usage: uv run consult.py ask [options] <conversation> <message.md> [attachment ...]
options: --endpoint NAME --model MODEL --config PATH --effort LEVEL --no-search --system PATH ... --out DIR

The conversation lives in <out>/conv_<conversation>.json, each reply in <out>/reply_<conversation>_<n>.md with the
sources the model cited listed at its end. The system instructions are fixed when the conversation is created; --system
on a later turn adds an instruction from that turn on. A reader-testing run saves its reader's conversation the same
way, so the reader can be asked further. Attachments are sent from copies named by their content in
<out>/consult_attachments/, so a later turn shows the model what it saw even if the original file changes.
"""

import argparse
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

from reader_testing import conversation, dispatch, endpoints, replies
from reader_testing.conversation import Conversation, Media, Segment
from reader_testing.endpoints import Entry

RULES = Path(__file__).resolve().parent.parent / "rules"
REDIRECT_TIMEOUT = 10
# Google's grounding links, as a citation's address or written into an answer (agy writes them as Markdown links).
REDIRECT = re.compile(
    r"https://vertexaisearch\.cloud\.google\.com/grounding-api-redirect/[\w\-=]+"
)


def snapshot(path: str | Path, store: Path) -> Media:
    """A copy of the file under a folder named by its content; the copy keeps the file's name, which the model is shown."""
    return conversation.stored(Media.of(path), store)


def segments(text: str, attachments: Iterable[Media]) -> list[Segment]:
    """The message, then each attachment after its name."""
    out: list[Segment] = [(text, False)]
    for media in attachments:
        out += [(f"\n\n（附件：{Path(media.path).name}）\n", False), (media, False)]
    return conversation.merged(out)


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
        return (
            urllib.parse.urljoin(url, location)
            if 300 <= e.code < 400 and location
            else url
        )
    except OSError:
        return url


def resolve(
    entry: Entry, citations: Iterable[replies.Citation], text: str
) -> dict[str, str]:
    """Google's grounding links are short-lived redirects; map each, cited or written in the answer, to the page it
    points at."""
    links = list(
        dict.fromkeys(
            [
                *(c.url for c in citations if REDIRECT.fullmatch(c.url)),
                *REDIRECT.findall(text),
            ]
        )
    )
    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(zip(links, pool.map(partial(_target, entry), links)))


def with_sources(
    text: str, citations: Iterable[replies.Citation], targets: dict[str, str]
) -> str:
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


def instructions(paths: list[str] | None) -> str:
    """The text of the system instruction files in order; none gives no instruction."""
    if paths == ["none"]:
        return ""
    return "\n\n".join(
        Path(p).read_text().strip() for p in paths or [str(RULES / "consult.md")]
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="与配置文件里的一个模型对话：征询意见、请它按写作规则审读文字，或者接着问读者测试里的读者。"
    )
    commands = ap.add_subparsers(dest="command", required=True)
    ask = commands.add_parser(
        "ask", help="发送一条消息：对话不存在时创建，存在时接着对话"
    )
    ask.add_argument(
        "--endpoint",
        help="配置文件 endpoints 里的接口名；不指定时，新对话用 endpoints 里的第一个接口，接着对话时沿用这个对话的接口",
    )
    ask.add_argument(
        "--model",
        help="换用这个接口上的另一个模型（如 gemini-4-carbon）；不指定时，新对话用配置里的 model，接着对话时沿用这个对话的模型",
    )
    ask.add_argument("--config", help="配置文件路径")
    ask.add_argument(
        "--effort",
        help="推理强度；不指定时取这个接口配置里的 effort；default 表示不传思考参数",
    )
    ask.add_argument(
        "--no-search",
        dest="search",
        action="store_false",
        help="这一轮不用联网搜索；配置里标为不支持搜索的接口本来就不用",
    )
    ask.add_argument(
        "--system",
        action="append",
        help="系统指令文件，可以给多次，按顺序拼接；新对话不给时用 rules/consult.md，给 none 表示不设。"
        "接着对话时给出，就作为从这一轮起追加的指令",
    )
    ask.add_argument(
        "--out", default=".", help="对话记录与回复所在的目录，默认为当前目录"
    )
    ask.add_argument("name")
    ask.add_argument("message")
    ask.add_argument(
        "attachments", nargs="*", help="随消息发送的文件，按扩展名判断类型"
    )
    a = ap.parse_args()
    out = Path(a.out)
    conv_path = out / f"conv_{a.name}.json"
    conv = Conversation.load(conv_path) if conv_path.exists() else None
    found = endpoints.load(a.config)
    name = a.endpoint or (
        conv.endpoint if conv and conv.endpoint else next(iter(found))
    )
    same = conv is not None and name == conv.endpoint
    entry = endpoints.endpoint(
        found,
        name,
        a.model or (conv.model if conv and same else None),
    )
    effort: str | None = (
        None if a.effort == "default" else a.effort or entry.get("effort")
    )
    added = ""
    if conv is None:
        conv = Conversation(instructions(a.system), endpoint=name, model=entry["model"])
    else:
        added = instructions(a.system) if a.system else ""
        conv.endpoint, conv.model = name, entry["model"]
    files = [snapshot(f, out / "consult_attachments") for f in a.attachments]
    conv.turns.append(
        conversation.user_turn(
            segments(Path(a.message).read_text(), files), system=added
        )
    )
    started = time.time()
    try:
        # A long background generation can be looked up at Google by this id while the script waits.
        reply = dispatch.send(
            entry,
            conv,
            effort,
            search=a.search,
            on_start=lambda started: print(f"[{started}]", file=sys.stderr, flush=True),
            on_retry=lambda n, e: print(
                f"[retry {n}: {e}]", file=sys.stderr, flush=True
            ),
        )
    except (replies.Retryable, RuntimeError) as e:
        sys.exit(f"{name}（{entry['model']}）的请求失败：{e}")
    if reply.refusal:
        sys.exit(
            f"{name}（{entry['model']}）的回答被 Anthropic 的安全分类器拒答，类别为 {reply.refusal}，这一轮没有保存。"
            "可以加 --effort default 去掉思考参数后重发，或者换用其他公司的模型。"
        )
    conversation.answered(conv, entry, reply)
    out.mkdir(parents=True, exist_ok=True)
    conv.save(conv_path)
    reply_path = (
        out / f"reply_{a.name}_{sum(t['role'] == 'assistant' for t in conv.turns)}.md"
    )
    targets = resolve(entry, reply.citations, reply.text)
    reply_path.write_text(
        REDIRECT.sub(
            lambda link: targets.get(link[0], link[0]),
            with_sources(reply.text, reply.citations, targets),
        )
    )
    flat: dict[str, int | float] = {}
    for usage in reply.usage:
        for k, v in usage.items():
            if not isinstance(v, bool) and isinstance(v, (int, float)):
                flat[k] = flat.get(k, 0) + v
    print(
        f"[elapsed={time.time() - started:.0f}s saved={reply_path.name} effort={effort or 'default'} searches={reply.searches} usage={flat}]\n"
    )
    print(reply_path.read_text())


if __name__ == "__main__":
    main()
