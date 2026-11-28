"""Interactive multi-turn session execution, rule attachment, media snapshotting, and source formatting."""

import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from reader_testing import conversation, dispatch, endpoints, replies
from reader_testing.conversation import Conversation, Media, Segment
from reader_testing.endpoints import Entry

REDIRECT_TIMEOUT = 10
# Google's grounding links, as a citation's address or written into an answer (agy writes them as Markdown links).
REDIRECT = re.compile(
    r"https://vertexaisearch\.cloud\.google\.com/grounding-api-redirect/[\w\-=]+"
)


@dataclass(frozen=True, slots=True)
class ChatOutcome:
    """Result of one completed chat turn persisted to disk."""

    reply_path: Path
    rendered_text: str
    elapsed: float
    effort: str | None
    searches: int
    usage: tuple[replies.Usage, ...]


def snapshot(path: str | Path, store: Path) -> Media:
    """A copy of the file under a folder named by its content; the copy keeps the file's name, which the model is shown."""
    return conversation.stored(Media.of(path), store)


def segments(
    text: str,
    rules: Iterable[tuple[str, str]] = (),
    attachments: Iterable[Media] = (),
) -> list[Segment]:
    """The message, any rules introduced on this turn, then each attachment after its name."""
    out: list[Segment] = [(text, False)]
    for label, content in rules:
        out.append((f"\n\n（以下规则自本轮起生效：{label}）\n{content}", False))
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


def resolve_redirects(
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
    if not links:
        return {}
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


def render_reply(entry: Entry, reply: replies.Reply) -> str:
    targets = resolve_redirects(entry, reply.citations, reply.text)
    return REDIRECT.sub(
        lambda link: targets.get(link[0], link[0]),
        with_sources(reply.text, reply.citations, targets),
    )


def send_turn(
    *,
    session_path: Path,
    conv: Conversation,
    entry: Entry,
    endpoint_name: str,
    effort: str | None,
    message_text: str,
    turn_rules: Sequence[tuple[str, str]] = (),
    attachment_paths: Sequence[str | Path] = (),
    search: bool = False,
    on_start: Callable[[str], None] | None = None,
    on_retry: Callable[[int, Exception], None] | None = None,
) -> ChatOutcome:
    """Sends one user turn, persists the updated session JSON, and writes the rendered reply file."""
    attachments = [
        snapshot(path, session_path.parent / "attachments") for path in attachment_paths
    ]
    conv.turns.append(
        conversation.user_turn(segments(message_text, turn_rules, attachments))
    )
    started = time.time()
    reply = dispatch.send(
        entry,
        conv,
        effort,
        search=search,
        on_start=on_start,
        on_retry=on_retry,
    )
    if reply.refusal:
        raise SystemExit(
            f"{endpoint_name}（{entry['model']}）的回答被 Anthropic 的安全分类器拒答，类别为 {reply.refusal}，这一轮没有保存。"
            "可尝试降低推理强度后重发，或换用其他模型族的模型。"
        )
    conversation.answered(conv, entry, reply)
    conv.save(session_path)
    turn_index = sum(t["role"] == "assistant" for t in conv.turns)
    reply_path = session_path.with_name(f"{session_path.stem}.reply.{turn_index}.md")
    rendered = render_reply(entry, reply)
    reply_path.write_text(rendered)
    return ChatOutcome(
        reply_path=reply_path,
        rendered_text=rendered,
        elapsed=time.time() - started,
        effort=effort,
        searches=reply.searches,
        usage=reply.usage,
    )
