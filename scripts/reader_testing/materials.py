"""Material splitting into numbered units, media snapshotting, and key.json validation."""

import json
import mimetypes
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NotRequired, TypedDict, cast

from reader_testing import conversation, schema
from reader_testing.conversation import Media
from reader_testing.replies import Body

END, CLOSE = "。！？!?", "”’」』）)\"'"
# A Markdown image on a line of its own: ![alt](path "title").
IMAGE_LINE = re.compile(r'!\[[^\]]*\]\(\s*<?([^)>\s]+)>?(?:\s+"[^"]*")?\s*\)')

# A unit is a sentence-like piece of text, or a file read as it is; units.json keeps a file as {"file": path}.
type Unit = str | Media
type StoredUnit = str | dict[str, str]


class Referent(TypedDict):
    unit: int
    expression: str
    means: str


class Question(TypedDict):
    q: str
    a: NotRequired[str]


class OpenQuestion(TypedDict):
    q: str


class Key(TypedDict, total=False):
    referents: list[Referent]
    questions: list[Question]
    open_questions: list[OpenQuestion]


KEY_SCHEMA: Body = {
    "type": "object",
    "properties": {
        "referents": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "unit": {"type": "integer"},
                    "expression": {"type": "string"},
                    "means": {"type": "string"},
                },
                "required": ["unit", "expression", "means"],
                "additionalProperties": False,
            },
        },
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "q": {"type": "string"},
                    "a": {"type": "string"},
                },
                "required": ["q"],
                "additionalProperties": False,
            },
        },
        "open_questions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"q": {"type": "string"}},
                "required": ["q"],
                "additionalProperties": False,
            },
        },
    },
    "additionalProperties": False,
}


def _norm_q(q: str) -> str:
    return re.sub(r"[\s，,。\.？\?！!、；;：:‘’“”\"'（）()]+", "", q)


BUILTIN_GENERAL_NORMS = {
    _norm_q(f"{prefix}你对{det}材料及其所涉的事项{more}{noun}")
    for prefix in ("读完以后", "阅读完成后")
    for det in ("这份", "这篇")
    for more in ("有什么", "还有什么")
    for noun in ("想法", "看法")
} | {
    "还有什么想说的",
    "有什么想法",
    "还有什么想法",
    "有什么看法",
    "还有什么看法",
}


def load_key(path: Path) -> Key:
    """Loads and validates key.json against KEY_SCHEMA and semantic constraints."""
    loaded: Any = json.loads(path.read_text())
    if problem := schema.mismatch(loaded, KEY_SCHEMA):
        raise SystemExit(f"{path} 格式有误：{problem}。")
    data = cast(Key, loaded)
    for i, ref in enumerate(data.get("referents", []), 1):
        if ref["unit"] < 1 or not ref["expression"].strip() or not ref["means"].strip():
            raise SystemExit(
                f"{path} 中的 referents[第 {i} 项] 必须包含正整数 unit 与非空字符串 expression、means。"
            )
    for i, item in enumerate(data.get("questions", []), 1):
        if not item["q"].strip():
            raise SystemExit(f"{path} 中的 questions[第 {i} 项] 必须包含非空字符串 q。")
    seen_open: set[str] = set()
    for i, oq in enumerate(data.get("open_questions", []), 1):
        q = oq["q"]
        if not q.strip():
            raise SystemExit(
                f"{path} 中的 open_questions[第 {i} 项] 必须包含非空字符串 q。"
            )
        norm = _norm_q(q)
        if norm in BUILTIN_GENERAL_NORMS:
            raise SystemExit(
                f"{path} 中的 open_questions[第 {i} 项] 与脚本自带的默认开放题重复，请从 open_questions 中删去该项"
                "（open_questions 仅填写定向开放题；不需要默认开放题时，另传 --no-open-questions）。"
            )
        if norm in seen_open:
            raise SystemExit(
                f"{path} 中的 open_questions[第 {i} 项] 与前面题目重复：{q}"
            )
        seen_open.add(norm)
    return data


def sentences(par: str) -> list[str]:
    out: list[str] = []
    cur, i = "", 0
    while i < len(par):
        cur += par[i]
        # The period of a list number ("1.") or of initials ("P.S.", "e.g.") does not end a sentence.
        if par[i] in END or (
            par[i] == "."
            and par[i + 1 : i + 2] == " "
            and not re.fullmatch(r"(\d+|[A-Za-z])\.", cur.strip())
            and not re.search(r"(^|\s)([A-Za-z]\.)+[A-Za-z]\.$", cur)
        ):
            while par[i + 1 : i + 2] and par[i + 1] in CLOSE:
                i += 1
                cur += par[i]
            out.append(cur.strip())
            cur = ""
        i += 1
    return out + ([cur.strip()] if cur.strip() else [])


def split_units(text: str, base: Path = Path()) -> list[Unit]:
    """Sentences, list items, table rows, code blocks and image lines; an image line naming a local file is that file."""
    units: list[Unit] = []
    para: list[str] = []
    fence: list[str] | None = None

    def flush() -> None:
        if para:
            units.extend(sentences(" ".join(para)))
            para.clear()

    for line in text.splitlines():
        s = line.strip()
        if fence is not None:
            fence.append(line)
            if s.startswith("```"):
                units.append("\n".join(fence))
                fence = None
        elif s.startswith("```"):
            flush()
            fence = [line]
        elif not s:
            flush()
        elif image := IMAGE_LINE.fullmatch(s):
            flush()
            target = base / image[1]
            units.append(Media.of(target.resolve()) if target.is_file() else s)
        elif re.match(r"#{1,6}\s", s) or s.startswith("|"):
            flush()
            if not re.fullmatch(r"\|[\s:|-]+\|?", s):
                units.append(s)
        elif re.match(r"([-*+]|\d+[.)])\s", s):
            flush()
            para.append(s)
        else:
            para.append(s)
    flush()
    return units + (["\n".join(fence)] if fence else [])


def split_file(path: Path) -> list[Unit]:
    """Splits a UTF-8 text document into units, keeping non-text or non-document files (e.g. images, PDFs, SVGs) whole."""
    mime = mimetypes.guess_type(path)[0]
    text = conversation.utf8(path.read_bytes())
    if text is None or (mime and not mime.startswith("text/")):
        return [Media.of(path.resolve())]
    return split_units(text, path.parent)


def frozen(units: Sequence[Unit], store: Path) -> list[Unit]:
    """Replaces each file unit with a content-hashed copy so saved runs keep the bytes as read."""
    return [
        unit if isinstance(unit, str) else conversation.stored(unit, store)
        for unit in units
    ]
