#!/usr/bin/env python3
# /// script
# requires-python = ">=3.15"
# dependencies = ["anthropic>=2.12", "openai>=3.57", "google-genai>=3.6", "httpx2>=2.16", "google-auth>=2.63"]
# ///
"""Reader testing CLI: split a material into units, run a reader model, and print a scoring report."""

import argparse
import json
import re
from pathlib import Path
from typing import Any

from reader_testing import cli_support, conversation, endpoints
from reader_testing.conversation import Conversation, Media
from reader_testing.materials import Key, StoredUnit, frozen, load_key, split_file
from reader_testing.reader import (
    DECLINED_ADVICE,
    FIELDS_OF,
    GENERAL_OPEN_AFTER,
    GENERAL_OPEN_ALONE,
    TURN_NAMES,
    UNIT_FIELDS,
    Declined,
    Mode,
    Run,
    after_reading,
    ask_turns,
    material,
    run_incremental,
    run_notes,
    whole_turns,
)
from reader_testing.report import print_report, steps_usage_line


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
    effort = cli_support.resolve_effort(a.effort, entry)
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
        conversation.load_persona(a.persona),
        endpoint=a.endpoint,
        model=entry["model"],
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
    print(steps_usage_line(result["steps"]))


def cmd_report(a: argparse.Namespace) -> None:
    print_report(a.runs, load_key(Path(a.key)) if a.key else {})


def split(a: argparse.Namespace) -> None:
    units = split_file(Path(a.text))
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
        action="extend",
        nargs="+",
        required=True,
        help="人设文件路径，可传入多个文件（空格分隔或重复 --persona）并按顺序拼接；内容作为读者对话的系统指令，建议以“你是……”开头",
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
    cli_support.add_model_args(
        r,
        endpoint_required=True,
        endpoint_help="配置文件 endpoints 中的接口名称",
        model_help="临时改用 --endpoint 所选接口上的其他模型；未指定时沿用配置中的 model",
        effort_help="临时覆盖 --endpoint 所选接口在配置中的推理强度；设为 default 表示不传思考参数",
    )
    r.add_argument(
        "--out",
        required=True,
        help="保存测试结果与读者对话记录的目录；目录中已存在同模式与同模型的结果文件时报错退出",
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
            cmd_report(a)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as e:
        raise SystemExit(f"error: {e}")
