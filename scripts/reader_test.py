#!/usr/bin/env python3
# /// script
# requires-python = ">=3.15"
# dependencies = ["anthropic>=2.12", "openai>=3.57", "google-genai>=3.6", "httpx2>=2.16", "google-auth>=2.63"]
# ///
"""Reader testing: split a material into units, have a model read it as a given person, print what to score.

A run is a conversation whose system instruction is the persona. Whole mode gives the material at once; incremental
mode gives one unit a turn, so what the reader wrote of each unit stays before it; notes mode reads each unit in a call
of its own, from the reader's notes, and its conversation starts once the last unit is read, from the notes. After
reading, the restatement, the questions, any directed open questions and a catch-all open question take a turn each;
the material, or the notes, go with the first turn that asks for anything.
"""

import argparse
import json
import mimetypes
import re
import sys
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict, cast

from reader_testing import conversation, dispatch, endpoints, replies
from reader_testing.conversation import Conversation, Media, Segment
from reader_testing.endpoints import Entry
from reader_testing.replies import Body, Usage

END, CLOSE = "。！？!?", "”’」』）)\"'"
# A Markdown image on a line of its own: ![alt](path "title").
IMAGE_LINE = re.compile(r'!\[[^\]]*\]\(\s*<?([^)>\s]+)>?(?:\s+"[^"]*")?\s*\)')
OUTSIDE = "理解时用到的、按你的背景本来不会知道、材料里也没有给出的知识"
# What a reader reports of each unit, in incremental and notes mode.
UNIT_FIELDS = {
    "bindings": "bindings：这个单元里每个指向别处的指称语（代词，省略了的主语或宾语，“这/该/前者”一类，编号、下标、长度、顺序一类关系名词，简称与标签），每项写 expression 与 means（它指什么；省略的成分写出补出的词）；无法确定所指时，means 写出几种候选，并加 unsure: true。",
    "belief": "belief：读到这里，你认为材料在讲什么、所描述的对象此刻处于什么状态，一两句话。",
    "revised": "revised：这个单元是否推翻了你之前的理解；推翻了就写之前以为什么、现在是什么，否则写 null。",
    "expect": "expect：你预计下一句会讲什么。",
    "outside_knowledge": f"outside_knowledge：{OUTSIDE}，每项一句。",
}
# What a whole-mode reader reports once it has read the material.
WHOLE_FIELDS = {
    "bindings": "bindings：材料里所有指向别处的指称语，每项写 unit、expression、means；无法确定所指时，means 写出几种候选，并加 unsure: true。",
    "backrefs": "backrefs：你读的时候需要回溯前文的位置，每项写 unit 与 why。",
    "outside_knowledge": f"outside_knowledge：{OUTSIDE}，每项写 unit 与 fact。",
}
# The JSON schema of each field, in the subset every endpoint enforces: an object lists all its properties as required
# and allows no others, so a field a reader may leave out takes null.
STRING: Body = {"type": "string"}
INTEGER: Body = {"type": "integer"}
BOOLEAN: Body = {"type": "boolean"}


def array(items: Body) -> Body:
    return {"type": "array", "items": items}


def record(**properties: Body) -> Body:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


UNIT_SCHEMAS: dict[str, Body] = {
    "bindings": array(record(expression=STRING, means=STRING, unsure=BOOLEAN)),
    "belief": STRING,
    "revised": {"type": ["string", "null"]},
    "expect": STRING,
    "outside_knowledge": array(STRING),
}
WHOLE_SCHEMAS: dict[str, Body] = {
    "bindings": array(
        record(unit=INTEGER, expression=STRING, means=STRING, unsure=BOOLEAN)
    ),
    "backrefs": array(record(unit=INTEGER, why=STRING)),
    "outside_knowledge": array(record(unit=INTEGER, fact=STRING)),
}
LOOKBACK = record(lookback=array(INTEGER), why=STRING)
RESTATED = record(restatement=STRING)
ANSWERED = record(answers=array(record(q=STRING, a=STRING)))
OPINED = record(opinions=array(record(n=INTEGER, a=STRING)))
GENERAL_OPINED = record(opinion=STRING)
# restatement is asked once the material is read, in a turn of its own.
type Mode = Literal["whole", "incremental", "notes"]
FIELDS_OF: dict[Mode, tuple[str, ...]] = {
    "whole": (*WHOLE_FIELDS, "restatement"),
    "incremental": (*UNIT_FIELDS, "restatement"),
    "notes": (*UNIT_FIELDS, "restatement"),
}
MATERIAL_HEAD = "下面是一份材料，按顺序分成带编号的单元：\n"
REPORT = "读完以后只输出一个 JSON 对象，字段：\n{fields}"
# Only for a material with files. A part of a picture can point elsewhere as words do; and models misread lines,
# arrows and small print, so the visual fact a reader went by shows what to check in the original.
VISUAL_BINDINGS = "非文本单元中起同样指向作用的成分也列入 bindings，在 expression 中写出该成分是什么、位于单元中的什么位置。"
VISUAL_FACTS = "回答或判断依赖图中的视觉关系时，写出你看到的视觉事实与它的位置。"
UNITS_FIRST = "我会把一份材料按顺序分成单元，一次给你一个。每次只根据已经读到的内容作答，不猜后文。\n\n"
UNIT_ASK = "只输出一个 JSON 对象，字段：\n{fields}"
NOTES_HEAD = """你在逐个单元地读一份材料，但看不到已读的原文，只有你自己记的笔记（最多 {cap} 条，每条一句）。理解刚读到的单元时，如果非回溯前文不可，可以按编号申请查阅已读的单元，每读一个新单元至多申请 {lookback} 个；申请会被记录，非必要不要申请。
你的笔记：
"""
NOTES_NOW = "刚读到（第 {k} 个单元，共 {n} 个）：\n"
NOTES_FIELD = "notes：更新后的笔记，至多 {cap} 条，留下后面还会用到的内容。"
OFFER = '需要查阅时，只输出 {{"lookback": [编号], "why": "为什么"}}，这一步还能申请 {budget} 个单元。否则'
NO_OFFER = "这一步不能申请查阅。"
NOTES_READ = "你刚读完一份材料，现在看不到原文，只有你的笔记：\n{notes}\n\n"
RESTATE = '用你自己的话，按顺序复述这份材料讲的机制或要点。只输出一个 JSON 对象：{"restatement": "你的复述"}'
QUESTIONS = '回答下面的问题。只输出一个 JSON 对象：{{"answers": [{{"q": "问题", "a": "你的回答"}}]}}\n{questions}'
OPEN = (
    "回答下面的问题：说出你的回答针对的是哪项具体内容（{cite}），理由是什么。"
    '只输出一个 JSON 对象：{{"opinions": [{{"n": 题号, "a": "你的回答"}}]}}\n{questions}'
)
GENERAL_OPEN_ALONE = "读完以后，你对这份材料及其所涉的事项有什么想法？"
GENERAL_OPEN_AFTER = "读完以后，你对这份材料及其所涉的事项还有什么想法？"
GENERAL_OPEN = '{stem}说出你的想法针对的是哪项具体内容（{cite}），理由是什么。只输出一个 JSON 对象：{{"opinion": "你的回答"}}'
TURN_NAMES = {
    "report": "读后报告",
    "restatement": "复述",
    "questions": "理解题",
    "opinions": "定向开放题",
    "general_open": "默认开放题",
}
DECLINED_ADVICE = (
    "Anthropic 的文档指出，把被拒的请求原样重发给同一个模型，通常仍会被拒。可调整以下三项之一后重新运行：\n"
    "1. 类别为 reasoning_extraction 时，在人设文件中如实交代待测文字的作者（如“一个 AI 助手”）。"
    "人设未交代作者，或用“你此前的回答”等指向读者本人的说法称呼待测文字时，请求比如实交代作者时更易被归入这一类。\n"
    "2. 在命令行添加 --effort default，脚本将不在请求中传入思考参数（thinking 与 effort），担任读者的模型不变。\n"
    "3. 换用其他模型族的模型担任该读者。"
)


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


KEY_FIELDS = ("referents", "questions", "open_questions")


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
    """Loads and validates key.json."""
    loaded: Any = json.loads(path.read_text())
    if not isinstance(loaded, dict):
        raise SystemExit(f"{path} 必须是 JSON 对象。")
    data = cast(dict[str, Any], loaded)
    if unknown := [k for k in data if k not in KEY_FIELDS]:
        raise SystemExit(
            f"{path} 含有未定义的字段：{'、'.join(unknown)}；允许的字段：{'、'.join(KEY_FIELDS)}。"
        )
    for field_name in KEY_FIELDS:
        if field_name in data and not isinstance(data[field_name], list):
            raise SystemExit(f"{path} 中的 {field_name} 必须是数组。")
    for i, item in enumerate(cast(list[Any], data.get("referents", [])), 1):
        if not isinstance(item, dict):
            raise SystemExit(f"{path} 中的 referents[第 {i} 项] 必须是 JSON 对象。")
        ref = cast(dict[str, Any], item)
        unit, exp, means = ref.get("unit"), ref.get("expression"), ref.get("means")
        if (
            type(unit) is not int
            or unit < 1
            or not isinstance(exp, str)
            or not exp.strip()
            or not isinstance(means, str)
            or not means.strip()
        ):
            raise SystemExit(
                f"{path} 中的 referents[第 {i} 项] 必须包含正整数 unit 与非空字符串 expression、means。"
            )
    for i, item in enumerate(cast(list[Any], data.get("questions", [])), 1):
        if not isinstance(item, dict):
            raise SystemExit(f"{path} 中的 questions[第 {i} 项] 必须是 JSON 对象。")
        q_obj = cast(dict[str, Any], item)
        q, a_val = q_obj.get("q"), q_obj.get("a")
        if (
            not isinstance(q, str)
            or not q.strip()
            or ("a" in q_obj and not isinstance(a_val, str))
        ):
            raise SystemExit(
                f"{path} 中的 questions[第 {i} 项] 必须为包含非空字符串 q（及可选字符串 a）的对象。"
            )
    seen_open: set[str] = set()
    for i, item in enumerate(cast(list[Any], data.get("open_questions", [])), 1):
        if not isinstance(item, dict):
            raise SystemExit(
                f"{path} 中的 open_questions[第 {i} 项] 必须是仅含 q 字段的 JSON 对象（不能直接写字符串）。"
            )
        oq = cast(dict[str, Any], item)
        if "a" in oq:
            raise SystemExit(
                f"{path} 中的 open_questions[第 {i} 项] 不应包含标准答案字段 a（有预设判断的问题请改放 questions，或删去 a）。"
            )
        if extra := [k for k in oq if k != "q"]:
            raise SystemExit(
                f"{path} 中的 open_questions[第 {i} 项] 含有未定义字段：{'、'.join(extra)}（仅允许 q）。"
            )
        q = oq.get("q")
        if not isinstance(q, str) or not q.strip():
            raise SystemExit(
                f"{path} 中的 open_questions[第 {i} 项] 必须包含非空字符串 q。"
            )
        norm = _norm_q(q)
        if norm in BUILTIN_GENERAL_NORMS:
            raise SystemExit(
                f"{path} 中的 open_questions[第 {i} 项] 与脚本自带的默认开放题重复，请从 open_questions 中删去该项（open_questions 仅填写定向开放题；不需要默认开放题时，另传 --no-open-questions）。"
            )
        if norm in seen_open:
            raise SystemExit(
                f"{path} 中的 open_questions[第 {i} 项] 与前面题目重复：{q}"
            )
        seen_open.add(norm)
    return cast(Key, data)


type Parsed = dict[str, Any]
# A unit is a sentence-like piece of text, or a file read as it is; units.json keeps a file as {"file": path}.
type Unit = str | Media
type StoredUnit = str | dict[str, str]


class Step(TypedDict):
    # A unit's number, or the turn after reading: report, restatement, questions, opinions, general_open.
    k: int | str
    reply: Parsed
    usage: list[Usage]
    lookback: NotRequired[list[int]]
    why: NotRequired[list[Any]]


class Declined(Exception):
    """Anthropic's classifier refused a step; the run stops there."""

    def __init__(self, step: Step) -> None:
        super().__init__()
        self.step = step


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


def retried(attempt: int, error: Exception) -> None:
    print(f"retry {attempt}: {error}", file=sys.stderr, flush=True)


def ask(
    entry: Entry,
    conv: Conversation,
    segments: Sequence[Segment],
    effort: str | None,
    schema: Body,
    advance: bool = True,
) -> tuple[Parsed, list[Usage]]:
    """Adds a user turn and gets its answer, given in JSON that conforms to schema, with the usage of the call. A
    refused turn leaves the conversation as it was."""
    conv.turns.append(conversation.user_turn(segments))
    try:
        reply = dispatch.send(
            entry, conv, effort, advance=advance, schema=schema, on_retry=retried
        )
    except (replies.Retryable, RuntimeError) as e:
        raise SystemExit(f"{entry['model']} 请求失败：{e}") from None
    # A refusal is reported, not worked around: changing the request is the caller's decision.
    if reply.refusal:
        conv.turns.pop()
        return {"raw": "refusal", "refusal": reply.refusal}, list(reply.usage)
    conversation.answered(conv, entry, reply)
    return json.loads(reply.text), list(reply.usage)


@dataclass
class Run:
    """A run's result and the reader's conversation, both written out after every step."""

    entry: Entry
    effort: str | None
    path: Path
    conv: Conversation
    result: dict[str, Any] = field(default_factory=lambda: dict[str, Any]())

    def record(self, step: Step) -> Step:
        self.result["steps"].append(step)
        self.path.write_text(json.dumps(self.result, ensure_ascii=False, indent=1))
        self.conv.save(self.path.with_name(f"conv_{self.path.stem}.json"))
        if "refusal" in step["reply"]:
            raise Declined(step)
        return step

    def turn(
        self,
        k: int | str,
        segments: Sequence[Segment],
        schema: Body,
        last: bool = False,
    ) -> Parsed:
        """One turn of the conversation; the last turn of a run leaves no cache breakpoint for a later call to read."""
        reply, usage = ask(
            self.entry, self.conv, segments, self.effort, schema, advance=not last
        )
        return self.record({"k": k, "reply": reply, "usage": usage})["reply"]


def visual(units: Iterable[Unit], fields: Collection[str]) -> str:
    if not any(isinstance(unit, Media) for unit in units):
        return ""
    return "\n" + (VISUAL_BINDINGS if "bindings" in fields else "") + VISUAL_FACTS


def shown(unit: Unit) -> list[Segment]:
    """A unit as the reader sees it; a file goes after its name."""
    return (
        [(unit, False)]
        if isinstance(unit, str)
        else [(f"（{Path(unit.path).name}）\n", False), (unit, False)]
    )


def numbered(k: int, unit: Unit) -> list[Segment]:
    return [(f"[{k}] ", False), *shown(unit), ("\n", False)]


def material(units: Sequence[Unit]) -> list[Segment]:
    return [
        (MATERIAL_HEAD, False),
        *(piece for k, unit in enumerate(units, 1) for piece in numbered(k, unit)),
        ("\n", False),
    ]


# A turn after reading: its name in the result, its prompt and the schema of its answer.
type Asked = tuple[str, str, Body]


def after_reading(
    fields: Collection[str], key: Key, cite: str, general_open: bool = True
) -> list[Asked]:
    """The turns after reading, in order: the restatement, the questions, any directed open questions,
    and optionally the catch-all open question."""
    turns: list[Asked] = []
    if "restatement" in fields:
        turns.append(("restatement", RESTATE, RESTATED))
    if asked := [q["q"] for q in key.get("questions", [])]:
        turns.append(
            (
                "questions",
                QUESTIONS.format(questions="\n".join(f"- {q}" for q in asked)),
                ANSWERED,
            )
        )
    directed = [q["q"] for q in key.get("open_questions", [])]
    if directed:
        turns.append(
            (
                "opinions",
                OPEN.format(
                    cite=cite,
                    questions="\n".join(f"{n}. {q}" for n, q in enumerate(directed, 1)),
                ),
                OPINED,
            )
        )
    if general_open:
        stem = GENERAL_OPEN_AFTER if directed else GENERAL_OPEN_ALONE
        turns.append(
            (
                "general_open",
                GENERAL_OPEN.format(stem=stem, cite=cite),
                GENERAL_OPINED,
            )
        )
    return turns


def ask_turns(run: Run, turns: Sequence[Asked], lead: Sequence[Segment] = ()) -> None:
    """Asks the turns in order; lead (the material, or the notes) goes with the first."""
    for i, (k, text, schema) in enumerate(turns):
        run.turn(
            k,
            conversation.merged([*(lead if i == 0 else ()), (text, False)]),
            schema,
            last=i == len(turns) - 1,
        )


def whole_turns(
    units: Sequence[Unit],
    fields: Collection[str],
    key: Key,
    general_open: bool = True,
) -> list[Asked]:
    names = [name for name in WHOLE_FIELDS if name in fields]
    asked = REPORT.format(
        fields="\n".join(WHOLE_FIELDS[name] for name in names)
    ) + visual(units, names)
    report = (
        [("report", asked, record(**{name: WHOLE_SCHEMAS[name] for name in names}))]
        if names
        else []
    )
    after = after_reading(
        fields, key, "涉及具体内容时写出单元编号", general_open=general_open
    )
    if not names and after and (vis := visual(units, ())):
        k, text, schema = after[0]
        after[0] = (k, text + vis, schema)
    return report + after


def run_incremental(
    run: Run,
    units: Sequence[Unit],
    fields: Collection[str],
    key: Key,
    general_open: bool = True,
) -> None:
    names = [name for name in UNIT_FIELDS if name in fields]
    asked = UNIT_ASK.format(fields="\n".join(UNIT_FIELDS[name] for name in names))
    schema = record(**{name: UNIT_SCHEMAS[name] for name in names})
    after = after_reading(
        fields, key, "涉及具体内容时写出单元编号", general_open=general_open
    )
    for k, unit in enumerate(units, 1):
        lead = [(UNITS_FIRST, False)] if k == 1 else []
        run.turn(
            k,
            conversation.merged(
                [
                    *lead,
                    *numbered(k, unit),
                    (f"\n{asked}{visual([unit], names)}", False),
                ]
            ),
            schema,
            last=k == len(units) and not after,
        )
        print(f"unit {k}/{len(units)}", flush=True)
    ask_turns(run, after)


def notes_prompt(
    units: Sequence[Unit],
    k: int,
    notes: list[str],
    looked: list[int],
    budget: int,
    cap: int,
    lookback: int,
    names: Sequence[str],
) -> list[Segment]:
    # The head is the same in every step, so a cache breakpoint closes it.
    recalled = (
        [
            ("你申请查阅的单元：\n", False),
            *(piece for i in looked for piece in numbered(i, units[i - 1])),
        ]
        if looked
        else []
    )
    offer = OFFER.format(budget=budget) if budget else NO_OFFER
    asked = "\n".join(
        [*(UNIT_FIELDS[name] for name in names), NOTES_FIELD.format(cap=cap)]
    )
    seen = [units[k - 1], *(units[i - 1] for i in looked)]
    tail = [
        ("\n".join(f"- {x}" for x in notes) or "（还没有笔记）", False),
        ("\n", False),
        *recalled,
        (NOTES_NOW.format(k=k, n=len(units)), False),
        *shown(units[k - 1]),
        (
            f"\n\n{offer}只输出一个 JSON 对象，字段：\n{asked}{visual(seen, names)}",
            False,
        ),
    ]
    return [
        (NOTES_HEAD.format(cap=cap, lookback=lookback), True),
        *conversation.merged(tail),
    ]


def notes_schema(names: Sequence[str], budget: int) -> Body:
    """A unit's report, or while lookup is offered, a choice between asking for units and the report. OpenAI takes no
    anyOf at the root of a schema, so the choice is the one property result."""
    report = record(**{name: UNIT_SCHEMAS[name] for name in names}, notes=array(STRING))
    return record(result={"anyOf": [LOOKBACK, report]}) if budget else report


def notes_step(
    run: Run,
    units: Sequence[Unit],
    k: int,
    notes: list[str],
    cap: int,
    lookback: int,
    names: Sequence[str],
) -> Step:
    """Reads unit k from the notes, in calls of their own; lookup stays offered while it can show units the reader has
    not had back."""
    looked: list[int] = []
    reasons: list[str] = []
    usage: list[Usage] = []
    limit = min(lookback, k - 1)
    while True:
        budget = limit - len(looked)
        prompt = notes_prompt(units, k, notes, looked, budget, cap, lookback, names)
        reply, used = ask(
            run.entry,
            Conversation(run.conv.system),
            prompt,
            run.effort,
            notes_schema(names, budget),
            advance=False,
        )
        if budget and "result" in reply:
            reply = cast(Parsed, reply["result"])
        usage += used
        if not budget or "lookback" not in reply:
            return {
                "k": k,
                "lookback": looked,
                "why": reasons,
                "reply": reply,
                "usage": usage,
            }
        wanted: list[int] = reply["lookback"]
        grant = [i for i in dict.fromkeys(wanted) if 1 <= i < k and i not in looked][
            :budget
        ]
        if grant:
            looked += grant
            reasons.append(reply["why"])
        else:
            # An empty or already-seen request withdraws the offer so the next call must submit the report.
            limit = len(looked)


def run_notes(
    run: Run,
    units: Sequence[Unit],
    fields: Collection[str],
    key: Key,
    cap: int,
    lookback: int,
    general_open: bool = True,
) -> None:
    names = [name for name in UNIT_FIELDS if name in fields]
    notes: list[str] = []
    for k in range(1, len(units) + 1):
        step = run.record(notes_step(run, units, k, notes, cap, lookback, names))
        print(
            f"unit {k}/{len(units)} lookback={step.get('lookback') or '-'}", flush=True
        )
        notes = [note[:120] for note in step["reply"]["notes"]][:cap]
    # The notes reader has no text to cite by number, only what it remembers.
    lead = [
        (
            NOTES_READ.format(
                notes="\n".join(f"- {x}" for x in notes) or "（没有笔记）"
            ),
            False,
        )
    ]
    ask_turns(
        run,
        after_reading(
            fields, key, "涉及具体内容时写出你记得的说法", general_open=general_open
        ),
        lead,
    )


def frozen(units: Sequence[Unit], store: Path) -> list[Unit]:
    """The units with each file replaced by a copy under a folder named by its content, so the saved conversation shows
    the reader what it read even after the original changes."""
    return [
        unit if isinstance(unit, str) else conversation.stored(unit, store)
        for unit in units
    ]


def run(a: argparse.Namespace) -> None:
    if a.notes_cap < 0 or a.lookback < 0:
        raise SystemExit("--notes-cap 与 --lookback 不能为负数。")
    mode: Mode = a.mode
    fields: tuple[str, ...] = FIELDS_OF[mode] if a.fields is None else tuple(a.fields)
    if unknown := [name for name in fields if name not in FIELDS_OF[mode]]:
        raise SystemExit(
            f"{mode} 模式没有字段 {'、'.join(unknown)}；可选的字段：{'、'.join(FIELDS_OF[mode])}"
        )
    if mode == "incremental" and not any(name in UNIT_FIELDS for name in fields):
        raise SystemExit(
            f"递增模式至少要选一个逐单元报告的字段：{'、'.join(UNIT_FIELDS)}。"
        )
    key: Key = load_key(Path(a.key)) if a.key else {}
    general_open = not a.no_open_questions
    if not general_open and key.get("open_questions"):
        raise SystemExit(
            "--no-open-questions 不能与 key.json 中非空的 open_questions 同时使用。"
        )
    after = after_reading(fields, key, "", general_open=general_open)
    if mode == "whole" and not whole_turns([], fields, key, general_open=general_open):
        raise SystemExit(
            "通读模式没有要读者回答的内容：请至少选择一个报告字段，提供含问题的 key.json，或取消 --no-open-questions。"
        )
    if (
        mode == "notes"
        and not after
        and not any(name in UNIT_FIELDS for name in fields)
    ):
        raise SystemExit(
            "笔记模式没有要读者报告的内容：请至少选择一个逐单元或阅读后报告的字段，提供含问题的 key.json，或取消 --no-open-questions。"
        )
    stored: list[StoredUnit] = json.loads(Path(a.units).read_text())
    for i, ref in enumerate(key.get("referents", []), 1):
        if ref["unit"] > len(stored):
            raise SystemExit(
                f"{a.key} 中的 referents[第 {i} 项] 指向第 {ref['unit']} 个单元，但 {a.units} 只有 {len(stored)} 个单元。"
            )
    entry = endpoints.endpoint(endpoints.load(a.config), a.endpoint, a.model)
    effort: str | None = (
        None if a.effort == "default" else a.effort or entry.get("effort")
    )
    out = Path(a.out)
    # Named by model: one endpoint runs several models, and the report labels each result by its file.
    path = out / f"{mode}-{re.sub(r'[^\w.-]+', '_', entry['model'])}.json"
    if path.exists():
        raise SystemExit(f"{path} 已经存在；重新运行请更换 --out 目录。")
    out.mkdir(parents=True, exist_ok=True)
    units = frozen(
        [unit if isinstance(unit, str) else Media.of(unit["file"]) for unit in stored],
        out / "files",
    )
    conv = Conversation(
        Path(a.persona).read_text().strip(), endpoint=a.endpoint, model=entry["model"]
    )
    directed_stems = [q["q"] for q in key.get("open_questions", [])]
    general_stem = (
        (GENERAL_OPEN_AFTER if directed_stems else GENERAL_OPEN_ALONE)
        if general_open
        else None
    )
    result: dict[str, Any] = {
        "mode": mode,
        "fields": list(fields),
        "open_questions": directed_stems,
        "general_open": general_stem,
        "endpoint": a.endpoint,
        "model": entry["model"],
        "steps": [],
    }
    current = Run(entry, effort, path, conv, result)
    planned = (
        whole_turns(units, fields, key, general_open=general_open)
        if mode == "whole"
        else []
    )
    after_names = [k for k, _, _ in after]
    match mode:
        case "whole":
            plan_names = [k for k, _, _ in planned]
        case "incremental":
            plan_names = [f"1..{len(units)}", *after_names]
        case "notes":
            plan_names = [f"notes(1..{len(units)})", *after_names]
    print(f"turns: {', '.join(plan_names)}", flush=True)
    try:
        match mode:
            case "whole":
                ask_turns(current, planned, material(units))
            case "incremental":
                run_incremental(current, units, fields, key, general_open=general_open)
            case "notes":
                run_notes(
                    current,
                    units,
                    fields,
                    key,
                    a.notes_cap,
                    a.lookback,
                    general_open=general_open,
                )
    except Declined as e:
        step = e.step
        where = (
            f"第 {step['k']} 个单元"
            if isinstance(step["k"], int)
            else f"读完以后的“{TURN_NAMES[step['k']]}”一轮"
        )
        raise SystemExit(
            f"{a.endpoint}（{entry['model']}）在{where}被 Anthropic 的安全分类器拒答，类别为 {step['reply']['refusal']}；"
            f"已完成的步骤保存在 {path}。\n{DECLINED_ADVICE}"
        ) from None
    print(f"saved {path} ({len(result['steps'])} steps)")
    print(usage_line(result["steps"]))


def usage_line(steps: Iterable[Mapping[str, Any]]) -> str:
    # Field names and their meaning differ by provider, so the sums are printed under the provider's names.
    calls, total = 0, dict[str, float]()

    def add(prefix: str, obj: Mapping[str, Any]) -> None:
        for name, value in obj.items():
            match value:
                case bool():
                    pass
                case int() | float():
                    total[prefix + name] = total.get(prefix + name, 0) + value
                # Usage objects nest one level of details; a deeper map, such as a relay's per-item attribution, is keyed by ids.
                case dict() if not prefix:
                    add(f"{name}.", cast(Mapping[str, Any], value))
                case _:
                    pass

    for step in steps:
        for usage in step.get("usage", []):
            calls += 1
            add("", usage)
    return f"usage: calls={calls} " + " ".join(
        f"{k}={round(v, 4) if isinstance(v, float) else v}"
        for k, v in sorted(total.items())
    )


def _open_index(raw: Any) -> int | None:
    if type(raw) is int:
        return raw
    if isinstance(raw, str) and raw.isdigit():
        return int(raw)
    return None


def _error_marker(reply: Mapping[str, Any]) -> str | None:
    if declined := reply.get("refusal"):
        return f"[被拒答：{declined}]"
    if "raw" in reply:
        return "[未输出有效 JSON]"
    return None


def opinion_lines(key: Key, runs: Iterable[tuple[str, Mapping[str, Any]]]) -> list[str]:
    # Open questions have no answer to score against; each reader's answer is listed under its question.
    legacy = [q["q"] for q in key.get("open_questions", [])]
    directed: dict[str, list[str]] = {}
    fallback: dict[str, list[str]] = {}
    general: dict[str, list[str]] = {}
    for name, result in runs:
        qs: list[str] = (
            [str(x) for x in cast(list[Any], result["open_questions"])]
            if "open_questions" in result
            else legacy
        )
        for q in qs:
            directed.setdefault(q, [])
        g_stem: str | None = (
            cast(str | None, result.get("general_open"))
            if "general_open" in result
            else None
        )
        for s in cast(list[Mapping[str, Any]], result["steps"]):
            r = cast(Mapping[str, Any], s["reply"])
            k = s["k"]
            err = _error_marker(r)
            if k == "opinions":
                if err:
                    if qs:
                        for q in qs:
                            directed.setdefault(q, []).append(f"- {name}: {err}")
                    else:
                        fallback.setdefault("（未提供定向开放题题干）", []).append(
                            f"- {name}: {err}"
                        )
                    continue
                for o in cast(list[Mapping[str, Any]], r.get("opinions", [])):
                    raw_n = o.get("n")
                    idx = _open_index(raw_n)
                    if idx is not None and 1 <= idx <= len(qs):
                        directed.setdefault(qs[idx - 1], []).append(
                            f"- {name}: {o.get('a')}"
                        )
                    else:
                        fallback.setdefault(
                            f"（未对应到题干，n={raw_n!r}）", []
                        ).append(f"- {name}: {o.get('a')}")
            elif k == "general_open":
                label = g_stem or (GENERAL_OPEN_AFTER if qs else GENERAL_OPEN_ALONE)
                if err:
                    general.setdefault(label, []).append(f"- {name}: {err}")
                elif "opinion" in r:
                    general.setdefault(label, []).append(
                        f"- {name}: {r.get('opinion')}"
                    )
    lines: list[str] = []
    for n, (q, items) in enumerate(directed.items(), 1):
        if items:
            lines.append(f"\nQ{n}: {q}")
            lines.extend(items)
    for label, items in fallback.items():
        lines.append(f"\n{label}")
        lines.extend(items)
    for q, items in general.items():
        if items:
            lines.append(f"\n默认开放题：{q}")
            lines.extend(items)
    return lines


def report(a: argparse.Namespace) -> None:
    key: Key = load_key(Path(a.key)) if a.key else {}
    want: dict[int, list[Referent]] = {}
    for r in key.get("referents", []):
        want.setdefault(r["unit"], []).append(r)
    runs: list[tuple[str, dict[str, Any]]] = [
        (path, json.loads(Path(path).read_text())) for path in a.runs
    ]
    for path, result in runs:
        print(f"\n## {path}")
        print(usage_line(result["steps"]))
        for s in result["steps"]:
            r, k = s["reply"], s["k"]
            if declined := r.get("refusal"):
                print(f"[{k}] declined by Anthropic's classifier ({declined})")
            if "raw" in r:
                if not declined:
                    print(f"[{k}] reply was not JSON: {r['raw'][:160]!r}")
                continue
            for b in r.get("bindings", []):
                u = b.get("unit", k)
                exp = [
                    x
                    for x in want.get(u, [])
                    if x["expression"] in str(b.get("expression", ""))
                ]
                flag = (
                    "unsure "
                    if str(b.get("unsure", "")).lower() in ("true", "1", "yes")
                    else ""
                )
                if exp or flag:
                    print(
                        f"[{u}] {flag}{b.get('expression')} -> {b.get('means')} | key: {exp[0]['means'] if exp else '-'}"
                    )
            if r.get("revised"):
                print(f"[{k}] revised: {r['revised']}")
            for o in r.get("outside_knowledge", []):
                print(f"[{k}] outside: {o}")
            if s.get("lookback"):
                print(
                    f"[{k}] lookback {s['lookback']}: {' | '.join(map(str, s.get('why', [])))}"
                )
            for x in (r["backrefs"] if "backrefs" in r else r.get("reread", [])):
                print(f"[{x.get('unit')}] backrefs: {x.get('why')}")
            if "restatement" in r:
                print(f"[{k}] restatement: {r['restatement']}")
            for ans in r.get("answers", []):
                print(f"[{k}] Q: {ans.get('q')} A: {ans.get('a')}")
    if lines := opinion_lines(key, runs):
        print("\n## 开放题（不计分，仅供参考）")
        print("\n".join(lines))


def split(a: argparse.Namespace) -> None:
    # A file that is not text is one unit, read as it is.
    path = Path(a.text)
    mime = mimetypes.guess_type(path)[0]
    units = (
        [Media.of(path.resolve())]
        if mime and not mime.startswith("text/")
        else split_units(path.read_text(), path.parent)
    )
    stored: list[StoredUnit] = [
        unit if isinstance(unit, str) else {"file": unit.path} for unit in units
    ]
    Path(a.out).write_text(json.dumps(stored, ensure_ascii=False, indent=1))
    for i, unit in enumerate(units, 1):
        print(f"[{i}] {unit[:100] if isinstance(unit, str) else unit.path}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="切分待测材料，调用模型扮演指定读者阅读材料，并汇总读者的回答供判分。"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split", help="将待测材料切分为带编号的单元并保存为 units.json")
    s.add_argument("text", help="待切分的材料文件路径")
    s.add_argument("--out", required=True, help="输出 units.json 文件路径")
    r = sub.add_parser("run", help="经指定接口调用模型，由模型扮演读者阅读材料")
    r.add_argument("--units", required=True, help="split 生成的 units.json 路径")
    r.add_argument("--key", help="预设答案与定向开放题文件 key.json 的路径")
    r.add_argument(
        "--no-open-questions",
        action="store_true",
        help="关闭阅读结束后自动追问的默认开放题；不能与 key.json 中非空的 open_questions 同时使用",
    )
    r.add_argument(
        "--persona",
        required=True,
        help="人设文件的路径；文件内容作为读者对话的系统指令，建议以“你是……”开头",
    )
    r.add_argument(
        "--mode",
        choices=list(FIELDS_OF),
        required=True,
        help="阅读模式：whole（通读）、incremental（递增）或 notes（笔记）",
    )
    r.add_argument(
        "--fields",
        nargs="*",
        help="读者报告的字段；不写本参数时使用所选模式的全部字段（whole：bindings backrefs outside_knowledge restatement；"
        "incremental 与 notes：bindings belief revised expect outside_knowledge restatement；restatement 由读者在阅读结束后单独用一轮复述）；"
        "通读模式传入 --fields 而不跟字段名时，读者仅回答阅读后的问题（含默认开放题及 key.json 中的题目）；"
        "笔记模式在此情形下仍逐单元记录笔记并在阅读后回答问题；递增模式至少须选一个逐单元报告的字段",
    )
    r.add_argument("--endpoint", required=True, help="配置文件 endpoints 中的接口名称")
    r.add_argument(
        "--out",
        required=True,
        help="保存测试结果与读者对话记录的目录；目录中已存在同模式与同模型的结果文件时报错退出",
    )
    r.add_argument(
        "--model",
        help="临时改用 --endpoint 所选接口上的其他模型；未指定时沿用配置中的 model",
    )
    r.add_argument(
        "--config",
        help="配置文件路径；未指定时依次查找当前目录与技能目录下的 reader-testing.json",
    )
    r.add_argument(
        "--effort",
        help="临时覆盖 --endpoint 所选接口在配置中的推理强度；设为 default 表示不传思考参数",
    )
    r.add_argument(
        "--notes-cap",
        type=int,
        default=5,
        help="notes 模式下保留的笔记条数上限（默认 5）",
    )
    r.add_argument(
        "--lookback",
        type=int,
        default=2,
        help="notes 模式下阅读每个单元时允许申请查阅的已读单元数上限（默认 2）",
    )
    p = sub.add_parser("report", help="汇总测试结果并对照 key.json 输出待判分项")
    p.add_argument("runs", nargs="+", help="一个或多个结果 JSON 文件路径")
    p.add_argument("--key", help="预设答案与定向开放题文件 key.json 的路径")
    a = ap.parse_args()
    match a.cmd:
        case "split":
            split(a)
        case "run":
            run(a)
        case _:
            report(a)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as e:
        raise SystemExit(f"error: {e}")
