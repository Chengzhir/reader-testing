"""Conversation state, media storage, and endpoint identity shared by entry scripts, backends, and the dispatcher."""

import hashlib
import json
import mimetypes
import shutil
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict, cast

from reader_testing.endpoints import Entry
from reader_testing.replies import Reply, Usage


def utf8(raw: bytes) -> str | None:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


@dataclass(frozen=True, slots=True)
class Media:
    """A file the model reads as it is: as text when its bytes are UTF-8, whatever its extension, otherwise inline with
    the MIME type its extension gives."""

    path: str
    mime: str

    @classmethod
    def of(cls, path: str | Path) -> Media:
        if utf8(Path(path).read_bytes()) is not None:
            return cls(str(path), "text/plain")
        mime = mimetypes.guess_type(path)[0]
        if not mime:
            raise ValueError(f"无法从扩展名判断 {path} 的文件类型")
        return cls(str(path), mime)


def stored(media: Media, store: Path) -> Media:
    """A copy of media under a content-hashed folder keeping its filename, so saved turns read the bytes as sent."""
    source = Path(media.path)
    target = store / hashlib.sha256(source.read_bytes()).hexdigest()[:16] / source.name
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return Media(str(target.resolve()), media.mime)


type Piece = str | Media
# A piece of a user turn, and whether a cache breakpoint closes it (Claude only).
type Segment = tuple[Piece, bool]


class Origin(TypedDict):
    """The endpoint that produced an answer, which alone can read its raw output; base_url holds locator(entry)
    (an HTTP base URL, ssh://<host>, or '' for a local CLI), and model is kept for the record.
    """

    protocol: str
    base_url: str
    model: str


class Turn(TypedDict):
    role: Literal["user", "assistant"]
    text: str
    files: NotRequired[list[str]]
    # User turns: the pieces of the turn, each a text or a file, and whether a cache breakpoint closes it (Claude).
    segments: NotRequired[list[dict[str, Any]]]
    # User turns: an instruction added from this turn on, after the conversation's own system instruction.
    system: NotRequired[str]
    # Assistant turns.
    origin: NotRequired[Origin]
    thinking: NotRequired[str]
    raw: NotRequired[list[dict[str, Any]]]
    interaction_id: NotRequired[str]
    # The endpoint could not verify what it was handed back of this turn; the turn goes without its signature or
    # encrypted content from then on, or without its thinking block if the endpoint rejects unsigned thinking blocks.
    as_text: NotRequired[bool]
    drop_thinking: NotRequired[bool]
    usage: NotRequired[list[Usage]]


@dataclass(slots=True)
class Conversation:
    """A system instruction and turns; turns alternate user and assistant, a user turn last when sent. endpoint and
    model name the config entry the conversation is held with, so a later turn can go on with the same.
    """

    system: str = ""
    turns: list[Turn] = field(default_factory=lambda: list[Turn]())
    endpoint: str = ""
    model: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "system": self.system,
            "endpoint": self.endpoint,
            "model": self.model,
            "turns": self.turns,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Conversation:
        return cls(
            data.get("system", ""),
            cast(list[Turn], data.get("turns", [])),
            data.get("endpoint", ""),
            data.get("model", ""),
        )

    @classmethod
    def load(cls, path: Path) -> Conversation:
        return cls.from_json(json.loads(path.read_text()))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), ensure_ascii=False, indent=1))


def user_turn(segments: Sequence[Segment], system: str = "") -> Turn:
    """A user turn from text and files; the text of the turn is what a model shown it as text reads. system is an
    instruction that applies from this turn on."""
    pieces: list[dict[str, Any]] = [
        {"text": p} if isinstance(p, str) else {"file": p.path} for p, _ in segments
    ]
    for piece, (_, cached) in zip(pieces, segments):
        if cached:
            piece["cache"] = True
    text = "".join(p for p, _ in segments if isinstance(p, str))
    turn: Turn = {"role": "user", "text": text, "segments": pieces}
    if system:
        turn["system"] = system
    return turn


def turn_segments(turn: Turn) -> list[Segment]:
    if "segments" in turn:
        return [
            ((s["text"] if "text" in s else Media.of(s["file"])), bool(s.get("cache")))
            for s in turn["segments"]
        ]
    return [
        (turn["text"], False),
        *((Media.of(f), False) for f in turn.get("files", [])),
    ]


def merged(segments: Iterable[Segment]) -> list[Segment]:
    """Adjacent text segments joined into one; a cached segment still ends where it ended."""
    out: list[Segment] = []
    for piece, cached in segments:
        match out:
            case [*_, (str(text), False)] if isinstance(piece, str):
                out[-1] = (text + piece, cached)
            case _:
                out.append((piece, cached))
    return out


def locator(entry: Entry) -> str:
    """Where the endpoint lives: an HTTP base URL, an ssh://<destination> host, or '' for a local CLI."""
    if ssh := entry.get("ssh"):
        return f"ssh://{ssh}"
    return entry.get("base_url", "")


def origin(entry: Entry) -> Origin:
    return {
        "protocol": entry["protocol"],
        "base_url": locator(entry),
        "model": entry["model"],
    }


def same_endpoint(turn: Turn, entry: Entry) -> bool:
    """Whether the answer came from the endpoint the request goes to, which reads its output unless it has rejected it.
    Entries sharing a CLI protocol and host (local or the same ssh destination) share that CLI's session store.
    """
    made = turn.get("origin")
    return (
        made is not None
        and made["protocol"] == entry["protocol"]
        and made["base_url"] == locator(entry)
        and not turn.get("as_text")
    )


def instructions(conv: Conversation) -> str:
    """The system instruction and every instruction a user turn has added, for an endpoint that takes one instruction."""
    return "\n\n".join(
        s
        for s in [
            conv.system,
            *(t.get("system", "") for t in conv.turns if t["role"] == "user"),
        ]
        if s
    )


def answered(conv: Conversation, entry: Entry, reply: Reply) -> Turn:
    """Adds the answer to the conversation, with what it takes to hand its output back next time."""
    turn: Turn = {
        "role": "assistant",
        "text": reply.text,
        "origin": origin(entry),
        "usage": list(reply.usage),
    }
    if reply.thinking:
        turn["thinking"] = reply.thinking
    if reply.raw:
        turn["raw"] = [dict(r) for r in reply.raw]
    if reply.interaction_id:
        turn["interaction_id"] = reply.interaction_id
    conv.turns.append(turn)
    return turn
