#!/usr/bin/env python3
"""Reader testing: split a text into units, run model readers over it, print what to score."""
import argparse, json, re, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import endpoints, models

END, CLOSE = "。！？!?", "”’」』）)\"'"

RULES = """你是一位读者，背景如下：
{persona}
只用这个背景里会有的知识和文中写出的内容来理解；用到这两者以外的知识时，写进 outside_knowledge。{judging}"""
FIELDS = """bindings：这个单元里每个指向别处的指称语（代词，省略了的主语或宾语，“这/该/前者”一类，编号、下标、长度、顺序一类关系名词，简称与标签），每项写 expression 与 means（它指什么；省略的成分写出补出的词）；拿不准指的是什么时，means 写出几种候选，并加 unsure: true。
belief：读到这里，你认为文章在讲什么、所描述的对象此刻处于什么状态，一两句话。
revised：这个单元是否推翻了你之前的理解；推翻了就写之前以为什么、现在是什么，否则写 null。
expect：你预计下一句会讲什么。
outside_knowledge：理解这个单元时用到的文外知识，每项一句。"""
WHOLE_HEAD = """下面是一篇文字的全文，每个单元前标了编号：
{text}

读完后只输出一个 JSON 对象，字段：restatement（用自己的话按顺序复述全文讲的机制或要点）；bindings（全文所有指向别处的指称语，每项写 unit、expression、means；拿不准指的是什么时，means 写出几种候选，并加 unsure: true）；reread（你读的时候需要回头看的地方，每项写 unit 与 why）；outside_knowledge（每项写 unit 与 fact）；answers（每项写 q 与 a）。
{questions}

"""
WHOLE_PERSONA = """你的读者背景如下：
{persona}
只用这个背景里会有的知识和文中写出的内容来理解；用到这两者以外的知识时，写进 outside_knowledge。{judging}"""
# Readers who judge the content answer questions only: filling the comprehension fields first took most of a
# reader's output and left the opinions thin.
REVIEW_HEAD = """下面是一篇文字的全文，每个单元前标了编号：
{text}

读完后只输出一个 JSON 对象，字段：answers（每项写 q 与 a）。
{questions}

"""
REVIEW_PERSONA = """你的读者背景如下：
{persona}
所有问题都按你自己的知识、立场与目的回答。"""
JUDGING = "不评价文章写得好不好，只报告你此刻的理解。"
JUDGING_OPEN = "opinions 以外的字段不评价文章写得好不好，只报告你此刻的理解；opinions 以你自己的知识、立场与目的为准回答。"
# Multi-call modes put what every call of a run shares first and the unit number last, so the shared
# text forms a prefix that a cache can serve.
INC_HEAD = RULES + """
你在逐句读一篇文章。下面是已经读过的部分和刚读到的单元。只根据这些作答，不猜后文。
已读：
"""
INC_TAIL = """刚读到（第 {k} 个单元）：
{unit}

只输出一个 JSON 对象，字段：
""" + FIELDS
NOTES_HEAD = RULES + """
你在逐句读一篇文章，但看不到已读的原文，只有你自己记的笔记（最多 {cap} 条，每条一句）。理解刚读到的单元如果非回看前文不可，可以按编号要回至多 {lookback} 个单元；回看会被记录，没有必要不要回看。
你的笔记：
"""
NOTES_TAIL = """{notes}
{recalled}刚读到（第 {k} 个单元，共 {n} 个）：
{unit}

需要回看时，只输出 {{"lookback": [编号], "why": "为什么"}}。否则只输出一个 JSON 对象，字段：
""" + FIELDS + """
notes：更新后的笔记，至多 {cap} 条，留下后面还会用到的内容。"""
RECALL = RULES + """
你刚读完一篇文章，现在看不到原文，只有你的笔记：
{notes}
只输出一个 JSON 对象，字段：restatement（凭笔记复述文章讲的机制或要点）；answers（每项写 q 与 a）。
{questions}"""


def sentences(par):
    out, cur, i = [], "", 0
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


def split_units(text):
    units, para, fence = [], [], None
    def flush():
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


CONFIG = {}


def reader_entry(name):
    if not CONFIG:
        CONFIG.update(endpoints.load(None)[1])
    return endpoints.reader(CONFIG, name)


joined = models.joined


def ask(name, segments):
    """Return the reply text, the usage of every billed call it took, and a note on a refusal or None."""
    entry = reader_entry(name)
    effort = entry.get("effort", "medium")
    usages = []
    for attempt in range(3):
        try:
            text, usage, refusal = models.call(entry, segments, effort)
            usages.append(usage)
            if not refusal:
                return text, usages, None
            # Anthropic advises changing a declined request, not resending it; the change is to drop the
            # thinking and effort settings, under which a declined reading report has gone through.
            text, usage, again = models.call_at_defaults(entry, segments)
            usages.append(usage)
            note = {"category": refusal, "refused_again": bool(again)}
            return ('{"raw": "refusal"}' if again else text), usages, note
        except Exception as e:
            if attempt == 2:
                raise SystemExit(f"{name} 请求失败：{e}")
            time.sleep(5 * (attempt + 1))


def parse(reply):
    m = re.search(r"\{.*\}", reply, re.S)
    try:
        return json.loads(m.group(0)) if m else {"raw": reply}
    except json.JSONDecodeError:
        return {"raw": reply}


def ask_json(kind, segments, attempts=3):
    # Readers quote HTML such as class="slider round" without escaping the quotes, which loses the whole step.
    segments, usages = list(segments), []
    for attempt in range(attempts):
        reply, used, refusal = ask(kind, segments)
        usages += used
        parsed = parse(reply)
        if refusal:
            parsed["refusal"] = refusal
        # A reply that followed a refusal is kept as it is: asking again would send the declined request.
        if "raw" not in parsed or refusal or attempt == attempts - 1:
            return parsed, usages
        m = re.search(r"\{.*\}", reply, re.S)
        try:
            json.loads(m.group(0) if m else reply)
            problem = "回复里没有 JSON 对象"
        except json.JSONDecodeError as e:
            problem = f"第 {e.pos} 个字符处：{e.msg}"
        # Appended as a new segment so the cached prefix of the retry stays identical.
        segments = segments + [(f"\n\n同一个请求上一次得到的回复不是合法的 JSON（{problem}）。字符串里的双引号要写成 \\\"。只输出一个合法的 JSON 对象。", False)]


def numbered(units, ks):
    return "\n".join(f"[{k}] {units[k - 1]}" for k in ks) or "（无）"


def questions(key):
    qs = [q["q"] for q in key.get("questions", [])]
    return ("另外回答这些问题（answers 里逐题写）：\n" + "\n".join(f"- {q}" for q in qs)) if qs else "answers 写空数组。"


def open_questions(key, cite="涉及具体的地方写出单元编号"):
    # Asked after every structured field, so the answers to the comprehension questions come first.
    qs = [q["q"] for q in key.get("open_questions", [])]
    if not qs:
        return ""
    return (f"\n\n最后输出 opinions（每项写 n 与 a，n 是题号）。下面几题没有标准答案，按你自己的判断回答：说清针对的是什么（{cite}），理由是什么；"
            "没有想法就写“无”，不必凑：\n" + "\n".join(f"{n}. {q}" for n, q in enumerate(qs, 1)))


def judging(key):
    return JUDGING_OPEN if key.get("open_questions") else JUDGING


def whole_prompt(units, persona, key, cache_head):
    head = WHOLE_HEAD.format(text=numbered(units, range(1, len(units) + 1)), questions=questions(key) + open_questions(key))
    return [(head, cache_head), (WHOLE_PERSONA.format(persona=persona, judging=judging(key)), False)]


def review_prompt(units, persona, key, cache_head):
    head = REVIEW_HEAD.format(text=numbered(units, range(1, len(units) + 1)), questions=questions(key) + open_questions(key))
    return [(head, cache_head), (REVIEW_PERSONA.format(persona=persona), False)]


def with_reader_prompt(persona, entry):
    # A reader's own addition, for a habit of one model family that a shared prompt would impose on the others.
    extra = entry.get("prompt")
    return f"{persona}\n{extra.strip()}" if isinstance(extra, str) and extra.strip() else persona


def incremental_prompt(units, persona, k):
    # One segment per read unit, so step k+1 finds the entry step k wrote at unit k-1 (Claude looks back 20 blocks).
    before = [(f"[{i}] {units[i - 1]}\n", i == k - 1) for i in range(1, k)] or [("（无）\n", False)]
    return [(INC_HEAD.format(persona=persona, judging=JUDGING), True), *before, (INC_TAIL.format(k=k, unit=units[k - 1]), False)]


def notes_prompt(units, persona, k, notes, recalled, cap, lookback):
    tail = NOTES_TAIL.format(notes="\n".join(f"- {x}" for x in notes) or "（还没有笔记）", recalled=recalled,
                             k=k, n=len(units), unit=units[k - 1], cap=cap)
    return [(NOTES_HEAD.format(persona=persona, cap=cap, lookback=lookback, judging=JUDGING), True), (tail, False)]


# The notes reader has no text to cite by number, only what it remembers.
def recall_prompt(persona, notes, key):
    return RECALL.format(persona=persona, notes="\n".join(f"- {x}" for x in notes), judging=judging(key),
                         questions=questions(key) + open_questions(key, "涉及具体的地方写出你记得的说法"))


def run(a):
    units = json.loads(Path(a.units).read_text(encoding="utf-8"))
    persona = with_reader_prompt(Path(a.persona).read_text(encoding="utf-8").strip(), reader_entry(a.reader))
    key = json.loads(Path(a.key).read_text(encoding="utf-8")) if a.key else {}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n, steps = len(units), []
    if a.mode in ("whole", "review"):
        prompt = whole_prompt if a.mode == "whole" else review_prompt
        reply, usage = ask_json(a.reader, prompt(units, persona, key, a.cache_head))
        steps.append({"k": "all", "reply": reply, "usage": usage})
    elif a.mode == "incremental":
        def one(k):
            reply, usage = ask_json(a.reader, incremental_prompt(units, persona, k))
            return {"k": k, "reply": reply, "usage": usage}
        with ThreadPoolExecutor(a.workers) as pool:
            steps = list(pool.map(one, range(1, n + 1)))
    else:
        notes = []
        for k in range(1, n + 1):
            looked, recalled, usage = [], "", []
            while True:
                reply, used = ask_json(a.reader, notes_prompt(units, persona, k, notes, recalled, a.notes_cap, a.lookback))
                usage += used
                want = [i for i in reply.get("lookback", []) if isinstance(i, int) and 1 <= i < k and i not in looked]
                if not want or len(looked) >= a.lookback:
                    break
                looked += want[: a.lookback - len(looked)]
                recalled = "回看到的单元：\n" + numbered(units, looked) + "\n"
            notes = [str(x)[:120] for x in reply.get("notes", notes)][: a.notes_cap]
            steps.append({"k": k, "lookback": looked, "why": reply.get("why"), "reply": reply, "usage": usage})
            print(f"unit {k}/{n} lookback={looked or '-'}", flush=True)
        recall, usage = ask_json(a.reader, [(recall_prompt(persona, notes, key), False)])
        steps.append({"k": "recall", "reply": recall, "usage": usage})
    (out / f"{a.mode}-{a.reader}.json").write_text(json.dumps({"mode": a.mode, "reader": a.reader, "steps": steps}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"saved {out / f'{a.mode}-{a.reader}.json'} ({len(steps)} steps)")
    print(usage_line(steps))


def usage_line(steps):
    # Field names and their meaning differ by provider, so the sums are printed under the provider's names.
    calls, total = 0, {}
    def add(prefix, obj):
        for k, v in obj.items():
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                total[prefix + k] = total.get(prefix + k, 0) + v
            elif isinstance(v, dict):
                add(prefix + k + ".", v)
    for s in steps:
        for u in s.get("usage", []):
            calls += 1
            add("", u)
    return f"usage: calls={calls} " + " ".join(f"{k}={round(v, 4) if isinstance(v, float) else v}" for k, v in sorted(total.items()))


def opinion_lines(key, runs):
    # Open questions have no answer to score against; each reader's answer is listed under its question.
    lines = []
    for n, q in enumerate(key.get("open_questions", []), 1):
        lines.append(f"\nQ{n}: {q['q']}")
        for name, run in runs:
            for s in run["steps"]:
                lines += [f"- {name}: {o.get('a')}" for o in s["reply"].get("opinions", []) if str(o.get("n")) == str(n)]
    return lines


def report(a):
    key = json.loads(Path(a.key).read_text(encoding="utf-8")) if a.key else {}
    want = {}
    for r in key.get("referents", []):
        want.setdefault(r["unit"], []).append(r)
    runs = [(path, json.loads(Path(path).read_text(encoding="utf-8"))) for path in a.runs]
    for path, run in runs:
        print(f"\n## {path}")
        print(usage_line(run["steps"]))
        for s in run["steps"]:
            r, k = s["reply"], s["k"]
            if r.get("refusal"):
                n = r["refusal"]
                print(f"[{k}] declined by Anthropic's classifier ({n['category']}); retried without the thinking and effort settings: "
                      + ("declined again" if n["refused_again"] else "answered"))
            if "raw" in r:
                if not r.get("refusal"):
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
                print(f"[{k}] lookback {s['lookback']}: {s.get('why')}")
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


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split", help="split a text file into units.json and print them numbered")
    s.add_argument("text"); s.add_argument("--out", required=True)
    r = sub.add_parser("run", help="run one reader over units.json")
    r.add_argument("--units", required=True); r.add_argument("--persona", required=True); r.add_argument("--key")
    r.add_argument("--mode", choices=["whole", "incremental", "notes", "review"], required=True)
    r.add_argument("--reader", required=True, help="配置文件 readers 里的读者名"); r.add_argument("--out", required=True)
    r.add_argument("--config", help="配置文件路径；默认依次找当前目录与技能目录下的 reader-testing.json")
    r.add_argument("--notes-cap", type=int, default=5); r.add_argument("--lookback", type=int, default=2)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--cache-head", action="store_true", help="whole 与 review 模式在全文与题目末尾放缓存断点；1 小时 TTL 下本轮要有三个以上同族读者读同一篇才省，5 分钟 TTL 下两个就省")
    p = sub.add_parser("report", help="print bindings to score, against the key")
    p.add_argument("runs", nargs="+"); p.add_argument("--key")
    a = ap.parse_args()
    if a.cmd == "run":
        CONFIG.update(endpoints.load(a.config)[1])
    if a.cmd == "split":
        units = split_units(Path(a.text).read_text(encoding="utf-8"))
        Path(a.out).write_text(json.dumps(units, ensure_ascii=False, indent=1), encoding="utf-8")
        for i, u in enumerate(units, 1):
            print(f"[{i}] {u[:100]}")
    else:
        (run if a.cmd == "run" else report)(a)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError) as e:
        raise SystemExit(f"error: {e}")
