"""Reader-testing prompts, JSON schemas, and execution loops for whole, incremental, and notes modes."""

import json
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict, cast

from reader_testing import cli_support, conversation, dispatch, replies
from reader_testing.conversation import Conversation, Media, Segment
from reader_testing.endpoints import Entry
from reader_testing.materials import Key, Unit
from reader_testing.replies import Body, Usage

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

type Parsed = dict[str, Any]
# A turn after reading: its name in the result, its prompt and the schema of its answer.
type Asked = tuple[str, str, Body]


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
            entry,
            conv,
            effort,
            advance=advance,
            schema=schema,
            on_retry=cli_support.log_retry,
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
