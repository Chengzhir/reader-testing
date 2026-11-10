#!/usr/bin/env python3
# /// script
# requires-python = ">=3.15"
# dependencies = ["anthropic>=2.8", "openai>=3.49", "google-genai>=3.1"]
# ///
"""Reader testing: split a material into units, run model readers over it, print what to score."""
import argparse
import json
import mimetypes
import re
import time
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict, cast

import endpoints
import models
from endpoints import Entry
from models import Media, Segment, Usage

END, CLOSE = "。！？!?", "”’」』）)\"'"
# A Markdown image on a line of its own: ![alt](path "title").
IMAGE_LINE = re.compile(r'!\[[^\]]*\]\(\s*<?([^)>\s]+)>?(?:\s+"[^"]*")?\s*\)')

RULES = """你是一位读者，背景如下：
{persona}
只用这个背景里会有的知识和材料里给出的内容来理解；用到这两者以外的知识时，写进 outside_knowledge。{judging}"""
FIELDS = """bindings：这个单元里每个指向别处的指称语（代词，省略了的主语或宾语，“这/该/前者”一类，编号、下标、长度、顺序一类关系名词，简称与标签），每项写 expression 与 means（它指什么；省略的成分写出补出的词）；无法确定所指时，means 写出几种候选，并加 unsure: true。
belief：读到这里，你认为材料在讲什么、所描述的对象此刻处于什么状态，一两句话。
revised：这个单元是否推翻了你之前的理解；推翻了就写之前以为什么、现在是什么，否则写 null。
expect：你预计下一句会讲什么。
outside_knowledge：理解这个单元时用到的外部知识，每项一句。"""
MATERIAL_HEAD = "下面是一份材料，按顺序分成带编号的单元：\n"
WHOLE_TASK = """
读完后只输出一个 JSON 对象，字段：restatement（用自己的话按顺序复述材料讲的机制或要点）；bindings（材料里所有指向别处的指称语，每项写 unit、expression、means；无法确定所指时，means 写出几种候选，并加 unsure: true）；reread（你读的时候需要回溯前文的位置，每项写 unit 与 why）；outside_knowledge（每项写 unit 与 fact）；answers（每项写 q 与 a）。{visual}
{questions}

"""
WHOLE_PERSONA = """你的读者背景如下：
{persona}
只用这个背景里会有的知识和材料里给出的内容来理解；用到这两者以外的知识时，写进 outside_knowledge。{judging}"""
# Readers who judge the content answer questions only: filling the comprehension fields first took most of a
# reader's output and left the opinions thin.
REVIEW_TASK = """
读完后只输出一个 JSON 对象，字段：answers（每项写 q 与 a）。{visual}
{questions}

"""
# Only for a material with files. A part of a picture can point elsewhere as words do; and models misread lines,
# arrows and small print, so the visual fact a reader went by shows what to check in the original.
VISUAL_BINDINGS = "不是文字的单元里起同样指向作用的成分也列进 bindings，expression 写出它是什么、在单元里的什么位置。"
VISUAL_FACTS = "回答或判断依赖图中的视觉关系时，写出你看到的视觉事实与它的位置。"
REVIEW_PERSONA = """你的读者背景如下：
{persona}
所有问题都按你自己的知识、立场与目的回答。"""
JUDGING = "不评价材料的好坏，只报告你此刻的理解。"
JUDGING_OPEN = "opinions 以外的字段不评价材料的好坏，只报告你此刻的理解；opinions 以你自己的知识、立场与目的为准回答。"
# Multi-call modes put what every call of a run shares first and the unit number last, so the shared
# text forms a prefix that a cache can serve.
INC_HEAD = RULES + """
你在逐个单元地读一份材料。下面是已经读过的部分和刚读到的单元。只根据这些作答，不猜后文。
已读：
"""
INC_NOW = "刚读到（第 {k} 个单元）：\n"
INC_ASK = "只输出一个 JSON 对象，字段：\n" + FIELDS
NOTES_HEAD = RULES + """
你在逐个单元地读一份材料，但看不到已读的原文，只有你自己记的笔记（最多 {cap} 条，每条一句）。理解刚读到的单元时，如果非回溯前文不可，可以按编号申请查阅已读的单元，每读一个新单元至多申请 {lookback} 个；申请会被记录，非必要不要申请。
你的笔记：
"""
NOTES_NOW = "刚读到（第 {k} 个单元，共 {n} 个）：\n"
NOTES_ASK = "{offer}只输出一个 JSON 对象，字段：\n" + FIELDS + "\nnotes：更新后的笔记，至多 {cap} 条，留下后面还会用到的内容。"
OFFER = '需要查阅时，只输出 {{"lookback": [编号], "why": "为什么"}}，这一步还能申请 {budget} 个单元。否则'
NO_OFFER = "这一步不能申请查阅。"
RECALL = RULES + """
你刚读完一份材料，现在看不到原文，只有你的笔记：
{notes}
只输出一个 JSON 对象，字段：restatement（凭笔记复述材料讲的机制或要点）；answers（每项写 q 与 a）。
{questions}"""


class Referent(TypedDict):
    unit: int
    expression: str
    means: str


class Question(TypedDict):
    q: str
    a: NotRequired[str]


class Key(TypedDict, total=False):
    referents: list[Referent]
    questions: list[Question]
    open_questions: list[Question]


type Parsed = dict[str, Any]
type Mode = Literal["whole", "review", "incremental", "notes"]
# A unit is a sentence-like piece of text, or a file read as it is; units.json keeps a file as {"file": path}.
type Unit = str | Media
type StoredUnit = str | dict[str, str]


class Step(TypedDict):
    k: int | Literal["all", "recall"]
    reply: Parsed
    usage: list[Usage]
    lookback: NotRequired[list[int]]
    why: NotRequired[list[Any]]


RETRIES, REPAIRS = 2, 2
DECLINED_ADVICE = (
    "Anthropic 的文档指出，把被拒的请求原样重发给同一个模型，通常仍会被拒。可以改动以下三处之一再重跑：\n"
    "1. 类别为 reasoning_extraction 时，在人设文件里如实写明待测文字的作者（如“一个 AI 助手”）。"
    "人设没有写作者，或把作者写成“你此前的回答”这类指向读者本人的说法时，请求比如实写明作者时更容易被归入这一类："
    "经实测，在拒答多发的时段，这两种写法的请求都被拒，如实写明作者的请求都通过。\n"
    "2. 在命令行加 --effort default，请求里不再带思考参数（thinking 与 effort），担任读者的模型不变。"
    "经实测，以 cyber 或 reasoning_extraction 类被拒的请求，去掉思考参数后都通过了。\n"
    "3. 换用其他公司的模型担任这个读者，读者所属的模型族会随之改变。"
)


def sentences(par: str) -> list[str]:
    out: list[str] = []
    cur, i = "", 0
    while i < len(par):
        cur += par[i]
        # The period of a list number ("1.") or of initials ("P.S.", "e.g.") does not end a sentence.
        if par[i] in END or (par[i] == "." and par[i + 1:i + 2] == " "
                             and not re.fullmatch(r"(\d+|[A-Za-z])\.", cur.strip())
                             and not re.search(r"(^|\s)([A-Za-z]\.)+[A-Za-z]\.$", cur)):
            while par[i + 1:i + 2] and par[i + 1] in CLOSE:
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


def parse(reply: str) -> Parsed:
    m = re.search(r"\{.*\}", reply, re.S)
    try:
        return json.loads(m.group(0)) if m else {"raw": reply}
    except json.JSONDecodeError:
        return {"raw": reply}


def repair_note(reply: str) -> str:
    m = re.search(r"\{.*\}", reply, re.S)
    try:
        json.loads(m.group(0) if m else reply)
        problem = "回复里没有 JSON 对象"
    except json.JSONDecodeError as e:
        problem = f"第 {e.pos} 个字符处：{e.msg}"
    return f"\n\n同一个请求上一次得到的回复不是合法的 JSON（{problem}）。字符串里的双引号要写成 \\\"。只输出一个合法的 JSON 对象。"


def ask_json(entry: Entry, segments: Iterable[Segment]) -> tuple[Parsed, list[Usage]]:
    """One step's parsed reply and the usage of every billed call it took."""
    prompt, usages = list(segments), list[Usage]()
    failures = repairs = 0
    while True:
        try:
            reply = models.call(entry, prompt, entry.get("effort"))
        except models.Retryable as e:
            failures += 1
            if failures > RETRIES:
                raise SystemExit(f"{entry['model']} 请求失败：{e}") from None
            time.sleep(5 * failures)
            continue
        except RuntimeError as e:
            raise SystemExit(f"{entry['model']} 请求失败：{e}") from None
        usages.append(reply.usage)
        # A refusal is reported, not worked around: changing the request is the caller's decision.
        if reply.refusal:
            return {"raw": "refusal", "refusal": reply.refusal}, usages
        parsed = parse(reply.text)
        # Readers quote HTML such as class="slider round" without escaping the quotes, which loses the whole step.
        if "raw" in parsed and repairs < REPAIRS:
            repairs += 1
            prompt.append((repair_note(reply.text), False))
            continue
        return parsed, usages


def questions(key: Key) -> str:
    qs = [q["q"] for q in key.get("questions", [])]
    return ("另外回答这些问题（answers 里逐题写）：\n" + "\n".join(f"- {q}" for q in qs)) if qs else "answers 写空数组。"


def open_questions(key: Key, cite: str = "涉及具体内容时写出单元编号") -> str:
    # Asked after every structured field, so the answers to the comprehension questions come first.
    qs = [q["q"] for q in key.get("open_questions", [])]
    if not qs:
        return ""
    return (f"\n\n最后输出 opinions（每项写 n 与 a，n 是题号）。下面几题没有标准答案，按你自己的判断回答：说清针对的是什么（{cite}），理由是什么；"
            "没有想法就写“无”，不必凑：\n" + "\n".join(f"{n}. {q}" for n, q in enumerate(qs, 1)))


def judging(key: Key) -> str:
    return JUDGING_OPEN if key.get("open_questions") else JUDGING


def has_files(units: Iterable[Unit]) -> bool:
    return any(isinstance(unit, Media) for unit in units)


def numbered(k: int, unit: Unit, cached: bool = False) -> list[Segment]:
    """Unit k after its number, a file after its number and name; cached marks where the unit ends."""
    if isinstance(unit, str):
        return [(f"[{k}] {unit}\n", cached)]
    return [(f"[{k}]（{Path(unit.path).name}）\n", False), (unit, cached)]


def reading(now: str, unit: Unit, ask: str, files: bool) -> list[Segment]:
    """The unit just read, then what to report on it; a file goes after its name. Text alone is one segment."""
    shown: list[Segment] = [(unit, False)] if isinstance(unit, str) else [(f"（{Path(unit.path).name}）\n", False), (unit, False)]
    note = VISUAL_BINDINGS + VISUAL_FACTS + "\n" if files else ""
    return models.merged([(now, False), *shown, (f"\n\n{note}{ask}", False)])


def material(units: Sequence[Unit], task: str, cache_head: bool) -> list[Segment]:
    """The whole material in order, then the task; the text in between is joined, so a material of text alone is one
    segment, as the cache breakpoint at its end expects."""
    pieces = [piece for k, unit in enumerate(units, 1) for piece in numbered(k, unit)]
    return models.merged([(MATERIAL_HEAD, False), *pieces, (task, cache_head)])


def whole_prompt(units: Sequence[Unit], persona: str, key: Key, cache_head: bool) -> list[Segment]:
    task = WHOLE_TASK.format(visual=VISUAL_BINDINGS + VISUAL_FACTS if has_files(units) else "", questions=questions(key) + open_questions(key))
    return [*material(units, task, cache_head), (WHOLE_PERSONA.format(persona=persona, judging=judging(key)), False)]


def review_prompt(units: Sequence[Unit], persona: str, key: Key, cache_head: bool) -> list[Segment]:
    task = REVIEW_TASK.format(visual=VISUAL_FACTS if has_files(units) else "", questions=questions(key) + open_questions(key))
    return [*material(units, task, cache_head), (REVIEW_PERSONA.format(persona=persona), False)]


def with_reader_prompt(persona: str, entry: Entry) -> str:
    # A reader's own addition, for a habit of one model family that a shared prompt would impose on the others.
    extra = entry.get("prompt", "").strip()
    return f"{persona}\n{extra}" if extra else persona


def incremental_prompt(units: Sequence[Unit], persona: str, k: int) -> list[Segment]:
    # One segment per read unit, so step k+1 finds the entry step k wrote at unit k-1 (Claude looks back 20 blocks).
    before = [piece for i in range(1, k) for piece in numbered(i, units[i - 1], i == k - 1)] or [("（无）\n", False)]
    now = reading(INC_NOW.format(k=k), units[k - 1], INC_ASK, has_files(units[:k]))
    return [(INC_HEAD.format(persona=persona, judging=JUDGING), True), *before, *now]


def notes_prompt(units: Sequence[Unit], persona: str, k: int, notes: list[str], looked: list[int], budget: int, cap: int, lookback: int) -> list[Segment]:
    shown = [units[i - 1] for i in looked]
    recalled = [("你申请查阅的单元：\n", False), *(piece for i in looked for piece in numbered(i, units[i - 1]))] if looked else []
    ask = NOTES_ASK.format(offer=OFFER.format(budget=budget) if budget else NO_OFFER, cap=cap)
    tail = [("\n".join(f"- {x}" for x in notes) or "（还没有笔记）", False), ("\n", False), *recalled,
            *reading(NOTES_NOW.format(k=k, n=len(units)), units[k - 1], ask, has_files([units[k - 1], *shown]))]
    return [(NOTES_HEAD.format(persona=persona, cap=cap, lookback=lookback, judging=JUDGING), True), *models.merged(tail)]


def notes_step(entry: Entry, units: Sequence[Unit], persona: str, k: int, notes: list[str], lookback: int, cap: int) -> Step:
    """Read unit k from the notes; lookup stays offered while it can show units the reader has not had back."""
    looked: list[int] = []
    reasons: list[Any] = []
    usage: list[Usage] = []
    offered = True
    while True:
        budget = min(lookback, k - 1) - len(looked) if offered else 0
        reply, used = ask_json(entry, notes_prompt(units, persona, k, notes, looked, budget, cap, lookback))
        usage += used
        if "lookback" not in reply or not budget:
            return {"k": k, "lookback": looked, "why": reasons, "reply": reply, "usage": usage}
        requested = reply["lookback"]
        asked = cast(list[Any], requested) if isinstance(requested, list) else []
        grant = [i for i in dict.fromkeys(asked) if isinstance(i, int) and 1 <= i < k and i not in looked][:budget]
        if grant:
            looked += grant
            reasons.append(reply.get("why"))
        offered = bool(grant)


# The notes reader has no text to cite by number, only what it remembers.
def recall_prompt(persona: str, notes: list[str], key: Key) -> str:
    return RECALL.format(persona=persona, notes="\n".join(f"- {x}" for x in notes), judging=judging(key),
                         questions=questions(key) + open_questions(key, "涉及具体内容时写出你记得的说法"))


def run(a: argparse.Namespace) -> None:
    entry = endpoints.reader(endpoints.load(a.config), a.reader, a.model)
    if a.effort:
        entry["effort"] = None if a.effort == "default" else a.effort
    stored: list[StoredUnit] = json.loads(Path(a.units).read_text())
    units = [unit if isinstance(unit, str) else Media.of(unit["file"]) for unit in stored]
    persona = with_reader_prompt(Path(a.persona).read_text().strip(), entry)
    key: Key = json.loads(Path(a.key).read_text()) if a.key else {}
    mode: Mode = a.mode
    steps: list[Step] = []
    match mode:
        case "whole" | "review":
            prompt = whole_prompt if mode == "whole" else review_prompt
            reply, usage = ask_json(entry, prompt(units, persona, key, a.cache_head))
            steps.append({"k": "all", "reply": reply, "usage": usage})
        case "incremental":
            def one(k: int) -> Step:
                reply, usage = ask_json(entry, incremental_prompt(units, persona, k))
                return {"k": k, "reply": reply, "usage": usage}
            with ThreadPoolExecutor(a.workers) as pool:
                steps = list(pool.map(one, range(1, len(units) + 1)))
        case "notes":
            notes: list[str] = []
            for k in range(1, len(units) + 1):
                step = notes_step(entry, units, persona, k, notes, a.lookback, a.notes_cap)
                steps.append(step)
                print(f"unit {k}/{len(units)} lookback={step.get('lookback') or '-'}", flush=True)
                # Later units would be read from notes that skipped this one.
                if "refusal" in step["reply"]:
                    break
                notes = [str(x)[:120] for x in step["reply"].get("notes", notes)][: a.notes_cap]
            else:
                recall, usage = ask_json(entry, [(recall_prompt(persona, notes, key), False)])
                steps.append({"k": "recall", "reply": recall, "usage": usage})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # Named by model: one reader runs several models, and the report labels each result by its file.
    path = out / f"{mode}-{re.sub(r'[^\w.-]+', '_', entry['model'])}.json"
    path.write_text(json.dumps({"mode": mode, "reader": a.reader, "model": entry["model"], "steps": steps}, ensure_ascii=False, indent=1))
    print(f"saved {path} ({len(steps)} steps)")
    print(usage_line(steps))
    declined = [s for s in steps if "refusal" in s["reply"]]
    if declined:
        categories = "、".join(sorted({str(s["reply"]["refusal"]) for s in declined}))
        stopped = f"凭笔记逐句读停在第 {declined[0]['k']} 个单元，" if mode == "notes" else ""
        raise SystemExit(f"{a.reader}（{entry['model']}）有 {len(declined)} 步被 Anthropic 的安全分类器拒答，类别为 {categories}；"
                         f"{stopped}已完成的步骤保存在 {path}。\n{DECLINED_ADVICE}")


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
    return f"usage: calls={calls} " + " ".join(f"{k}={round(v, 4) if isinstance(v, float) else v}" for k, v in sorted(total.items()))


def opinion_lines(key: Key, runs: Iterable[tuple[str, Mapping[str, Any]]]) -> list[str]:
    # Open questions have no answer to score against; each reader's answer is listed under its question.
    lines: list[str] = []
    for n, q in enumerate(key.get("open_questions", []), 1):
        lines.append(f"\nQ{n}: {q['q']}")
        for name, run in runs:
            for s in run["steps"]:
                lines += [f"- {name}: {o.get('a')}" for o in s["reply"].get("opinions", []) if str(o.get("n")) == str(n)]
    return lines


def report(a: argparse.Namespace) -> None:
    key: Key = json.loads(Path(a.key).read_text()) if a.key else {}
    want: dict[int, list[Referent]] = {}
    for r in key.get("referents", []):
        want.setdefault(r["unit"], []).append(r)
    runs: list[tuple[str, dict[str, Any]]] = [(path, json.loads(Path(path).read_text())) for path in a.runs]
    for path, run in runs:
        print(f"\n## {path}")
        print(usage_line(run["steps"]))
        for s in run["steps"]:
            r, k = s["reply"], s["k"]
            declined = r.get("refusal")
            if declined:
                print(f"[{k}] declined by Anthropic's classifier ({declined})")
            if "raw" in r:
                if not declined:
                    print(f"[{k}] reply was not JSON: {r['raw'][:160]!r}")
                continue
            for b in r.get("bindings", []):
                u = b.get("unit", k)
                exp = [x for x in want.get(u, []) if x["expression"] in str(b.get("expression", ""))]
                flag = "unsure " if str(b.get("unsure", "")).lower() in ("true", "1", "yes") else ""
                if exp or flag:
                    print(f"[{u}] {flag}{b.get('expression')} -> {b.get('means')} | key: {exp[0]['means'] if exp else '-'}")
            if r.get("revised"):
                print(f"[{k}] revised: {r['revised']}")
            for o in r.get("outside_knowledge", []):
                print(f"[{k}] outside: {o}")
            if s.get("lookback"):
                print(f"[{k}] lookback {s['lookback']}: {' | '.join(map(str, s['why']))}")
            for x in r.get("reread", []):
                print(f"[{x.get('unit')}] reread: {x.get('why')}")
            if k in ("all", "recall"):
                if "restatement" in r:
                    print(f"[{k}] restatement: {r['restatement']}")
                for ans in r.get("answers", []):
                    print(f"[{k}] Q: {ans.get('q')} A: {ans.get('a')}")
    if key.get("open_questions"):
        print("\n## 开放题（不计分，仅供参考）")
        print("\n".join(opinion_lines(key, runs)))


def split(a: argparse.Namespace) -> None:
    # A file that is not text is one unit, read as it is.
    path = Path(a.text)
    mime = mimetypes.guess_type(path)[0]
    units = [Media.of(path.resolve())] if mime and not mime.startswith("text/") else split_units(path.read_text(), path.parent)
    stored: list[StoredUnit] = [unit if isinstance(unit, str) else {"file": unit.path} for unit in units]
    Path(a.out).write_text(json.dumps(stored, ensure_ascii=False, indent=1))
    for i, unit in enumerate(units, 1):
        print(f"[{i}] {unit[:100] if isinstance(unit, str) else unit.path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split", help="split a text file into units.json and print them numbered")
    s.add_argument("text"); s.add_argument("--out", required=True)
    r = sub.add_parser("run", help="run one reader over units.json")
    r.add_argument("--units", required=True); r.add_argument("--persona", required=True); r.add_argument("--key")
    r.add_argument("--mode", choices=["whole", "incremental", "notes", "review"], required=True)
    r.add_argument("--reader", required=True, help="配置文件 readers 里的读者名"); r.add_argument("--out", required=True)
    r.add_argument("--model", help="换用这个读者接口上的另一个模型（如 gemini-4-argon）；不指定时用配置里的 model")
    r.add_argument("--config", help="配置文件路径；默认依次找当前目录与技能目录下的 reader-testing.json")
    r.add_argument("--effort", help="覆盖配置里该读者的推理强度；default 表示不传思考参数，由模型取默认值")
    r.add_argument("--notes-cap", type=int, default=5); r.add_argument("--lookback", type=int, default=2)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--cache-head", action="store_true", help="whole 与 review 模式在材料与题目末尾放置缓存断点；1 小时 TTL 下本轮读同一份材料的同族读者有三个及以上时才节省费用，5 分钟 TTL 下两个即可")
    p = sub.add_parser("report", help="print bindings to score, against the key")
    p.add_argument("runs", nargs="+"); p.add_argument("--key")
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
    except (OSError, KeyError, ValueError) as e:
        raise SystemExit(f"error: {e}")
