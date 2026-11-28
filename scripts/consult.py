#!/usr/bin/env python3
# /// script
# requires-python = ">=3.15"
# dependencies = ["anthropic>=2.12", "openai>=3.57", "google-genai>=3.6", "httpx2>=2.16", "google-auth>=2.63"]
# ///
"""Consult a model from the reader-testing config in a conversation kept on disk.

usage: uv run consult.py [options] <conversation> <message.md> [attachment ...]
options: --endpoint NAME --model MODEL --config PATH --effort LEVEL --no-search --persona PATH ... --out DIR

The conversation lives in <out>/conv_<conversation>.json, each reply in <out>/reply_<conversation>_<n>.md with the
sources the model cited listed at its end. A new conversation requires --persona (repeatable to concatenate files in
order, or none for no persona); continuing an existing conversation rejects --persona. A reader-testing run saves its
reader's conversation the same way, so the reader can be asked further. Attachments are sent from copies named by their
content in <out>/consult_attachments/, so a later turn shows the model what it saw even if the original file changes.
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

from reader_testing import cli_support, conversation, dispatch, endpoints, replies
from reader_testing.conversation import Conversation, Media, Segment
from reader_testing.endpoints import Entry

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


def main() -> None:
    ap = argparse.ArgumentParser(
        description="与配置文件中某个接口上的模型多轮对话，用于征询意见、按写作规则审读文本，或继续向读者测试中的读者提问。"
    )
    cli_support.add_model_args(
        ap,
        endpoint_required=False,
        endpoint_help="配置文件 endpoints 中的接口名称；未指定时，新对话使用 endpoints 中的第一个接口，续接对话沿用原接口",
        model_help="临时改用该接口上的其他模型；未指定时，新对话使用配置中的 model，续接对话沿用原模型",
        effort_help="推理强度；未指定时读取该接口配置中的 effort；设为 default 表示不传思考参数",
    )
    ap.add_argument(
        "--no-search",
        dest="search",
        action="store_false",
        help="本轮关闭联网搜索；配置中 search 为 false 的接口始终不启用联网搜索",
    )
    ap.add_argument(
        "--persona",
        action="append",
        help="人设文件路径，可重复传入并按顺序拼接；新建对话时必须指定（常规征询可传 rules/consult.md，传入 none 表示不设人设）；"
        "续接已有对话时不得传入",
    )
    ap.add_argument(
        "--out", default=".", help="保存对话记录与回复文件的目录，默认为当前目录"
    )
    ap.add_argument(
        "name", help="对话名称（用于生成 conv_<名称>.json 与 reply_<名称>_<轮次>.md）"
    )
    ap.add_argument("message", help="本轮发送的消息正文文件路径")
    ap.add_argument(
        "attachments",
        nargs="*",
        help="随消息发送的附件路径；可按 UTF-8 解码的文件直接作为文本发送，其余文件按扩展名判断类型",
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
    effort = cli_support.resolve_effort(a.effort, entry)
    if conv is None:
        if not a.persona:
            raise SystemExit(
                "新建对话必须通过 --persona 指定人设文件（常规征询可传 rules/consult.md，不设人设请传 --persona none）。"
            )
        conv = Conversation(
            conversation.load_persona(a.persona, allow_none=True),
            endpoint=name,
            model=entry["model"],
        )
    else:
        if a.persona:
            raise SystemExit(
                "续接已有对话时不能再传入 --persona；对话的人设在创建时确定。"
            )
        conv.endpoint, conv.model = name, entry["model"]
    files = [snapshot(f, out / "consult_attachments") for f in a.attachments]
    conv.turns.append(
        conversation.user_turn(segments(Path(a.message).read_text(), files))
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
            on_retry=cli_support.log_retry,
        )
    except (replies.Retryable, RuntimeError) as e:
        sys.exit(f"{name}（{entry['model']}）的请求失败：{e}")
    if reply.refusal:
        sys.exit(
            f"{name}（{entry['model']}）的回答被 Anthropic 的安全分类器拒答，类别为 {reply.refusal}，这一轮没有保存。"
            "可添加 --effort default 移除思考参数后重发，或换用其他模型族的模型。"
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
    print(
        f"[elapsed={time.time() - started:.0f}s saved={reply_path.name} effort={effort or 'default'} "
        f"searches={reply.searches} {replies.usage_line(reply.usage)}]\n"
    )
    print(reply_path.read_text())


if __name__ == "__main__":
    main()
