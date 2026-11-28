#!/usr/bin/env python3
# /// script
# requires-python = ">=3.15"
# dependencies = ["anthropic>=2.12", "openai>=3.57", "google-genai>=3.6", "httpx2>=2.16", "google-auth>=2.63"]
# ///
"""Unified CLI for reader-testing: split, read, report, chat, and check."""

import argparse
import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from reader_testing import chat, conversation, dispatch, endpoints, replies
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
    ReadingRun,
    after_reading,
    ask_turns,
    material,
    run_incremental,
    run_notes,
    whole_turns,
)
from reader_testing.report import print_report, steps_usage_line

DEFAULT_NOTES_CAP = 5
DEFAULT_LOOKBACK = 2


def log_retry(attempt: int, error: Exception) -> None:
    print(f"[retry {attempt}: {error}]", file=sys.stderr, flush=True)


def load_persona(paths: Sequence[str]) -> str:
    if "none" in paths:
        if len(paths) > 1:
            raise SystemExit("--persona none 不能与其他人设文件同时传入。")
        return ""
    return conversation.join_files(paths)


def _add_model_args(
    parser: argparse.ArgumentParser,
    *,
    endpoint_required: bool,
    endpoint_help: str,
    model_help: str,
    effort_help: str,
) -> None:
    parser.add_argument("--endpoint", required=endpoint_required, help=endpoint_help)
    parser.add_argument("--model", help=model_help)
    parser.add_argument(
        "--config",
        help="配置文件路径；未指定时依次查找当前目录与技能目录下的 reader-testing.json",
    )
    parser.add_argument("--effort", help=effort_help)


def cmd_split(a: argparse.Namespace) -> None:
    units = split_file(Path(a.text))
    stored: list[StoredUnit] = [
        unit if isinstance(unit, str) else {"file": unit.path} for unit in units
    ]
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(stored, ensure_ascii=False, indent=1))
    for i, unit in enumerate(units, 1):
        print(f"[{i}] {unit[:100] if isinstance(unit, str) else unit.path}")


def cmd_read(a: argparse.Namespace) -> None:
    mode: Mode = a.mode
    if mode != "notes" and (a.notes_cap is not None or a.lookback is not None):
        raise SystemExit("--notes-cap 与 --lookback 仅用于 notes 模式。")
    notes_cap = DEFAULT_NOTES_CAP if a.notes_cap is None else a.notes_cap
    lookback = DEFAULT_LOOKBACK if a.lookback is None else a.lookback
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
    stored: list[StoredUnit] = json.loads(Path(a.units).read_text())
    for i, ref in enumerate(key.get("referents", []), 1):
        if ref["unit"] > len(stored):
            raise SystemExit(
                f"{a.key} 中的 referents[第 {i} 项] 指向第 {ref['unit']} 个单元，但 {a.units} 只有 {len(stored)} 个单元。"
            )
    entry = endpoints.endpoint(endpoints.load(a.config), a.endpoint, a.model)
    effort = endpoints.resolve_effort(a.effort, entry)
    out = Path(a.out_dir)
    # Named by model: one endpoint runs several models, and the report labels each result by its file.
    path = out / f"{mode}-{re.sub(r'[^\w.-]+', '_', entry['model'])}.json"
    if path.exists():
        raise SystemExit(f"{path} 已经存在；重新运行请更换 --out-dir 目录。")
    out.mkdir(parents=True, exist_ok=True)
    units = frozen(
        [unit if isinstance(unit, str) else Media.of(unit["file"]) for unit in stored],
        out / "files",
    )
    conv = Conversation(
        load_persona(a.persona),
        endpoint=a.endpoint,
        model=entry["model"],
        effort=effort,
    )
    directed_stems = [q["q"] for q in key.get("open_questions", [])]
    general_stem = GENERAL_OPEN_AFTER if directed_stems else GENERAL_OPEN_ALONE
    result: dict[str, Any] = {
        "mode": mode,
        "fields": list(fields),
        "persona": list(a.persona),
        "open_questions": directed_stems,
        "general_open": general_stem,
        "endpoint": a.endpoint,
        "model": entry["model"],
        "effort": effort,
        "steps": [],
    }
    current = ReadingRun(entry, effort, path, conv, result, on_retry=log_retry)
    after = after_reading(fields, key, "")
    planned = whole_turns(units, fields, key) if mode == "whole" else []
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
                run_incremental(current, units, fields, key)
            case "notes":
                run_notes(current, units, fields, key, notes_cap, lookback)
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
    print(f"session {current.conv_path}")
    print(steps_usage_line(result["steps"]))


def cmd_report(a: argparse.Namespace) -> None:
    print_report(a.runs, load_key(Path(a.key)) if a.key else {})


def cmd_chat(a: argparse.Namespace) -> None:
    personas: list[str] = a.persona or []
    rules: list[str] = a.rule or []
    creating = bool(personas)
    session_path = Path(a.session)
    if creating:
        if session_path.exists():
            raise SystemExit(
                f"对话文件 {session_path} 已存在；续接已有对话时不得传入 --persona。"
            )
    elif not session_path.exists():
        raise SystemExit(
            f"对话文件 {session_path} 不存在；新建对话必须传入 --persona（不设人设传 --persona none）。"
        )

    found = endpoints.load(a.config)
    existing = None if creating else Conversation.load(session_path)
    endpoint_name = a.endpoint or (
        existing.endpoint if existing and existing.endpoint else next(iter(found))
    )
    same = existing is not None and endpoint_name == existing.endpoint
    entry = endpoints.endpoint(
        found,
        endpoint_name,
        a.model or (existing.model if existing and same else None),
    )
    if a.effort is not None:
        effort = endpoints.resolve_effort(a.effort, entry)
    elif existing is not None and same:
        effort = existing.effort
    else:
        effort = entry.get("effort")

    if creating:
        conv = Conversation(
            load_persona(personas),
            endpoint=endpoint_name,
            model=entry["model"],
            effort=effort,
        )
    else:
        assert existing is not None
        conv = existing
        conv.endpoint, conv.model, conv.effort = endpoint_name, entry["model"], effort
    turn_rules = [(path, Path(path).read_text().strip()) for path in rules]

    outcome = chat.send_turn(
        session_path=session_path,
        conv=conv,
        entry=entry,
        endpoint_name=endpoint_name,
        effort=effort,
        message_text=Path(a.message).read_text(),
        turn_rules=turn_rules,
        attachment_paths=a.attachments,
        search=a.search,
        on_start=lambda started: print(f"[{started}]", file=sys.stderr, flush=True),
        on_retry=log_retry,
    )
    print(
        f"[elapsed={outcome.elapsed:.0f}s saved={outcome.reply_path} effort={outcome.effort or 'default'} "
        f"searches={outcome.searches} {replies.usage_line(outcome.usage)}]\n"
    )
    print(outcome.rendered_text)


def cmd_check(a: argparse.Namespace) -> None:
    if not a.endpoint and (a.model or a.effort):
        raise SystemExit("未指定 --endpoint 时不能传入 --model 或 --effort。")
    config_path = endpoints.find_config(a.config)
    found = endpoints.load(str(config_path))
    if not a.endpoint:
        print(f"config: {config_path}")
        first = next(iter(found))
        for name in found:
            info = endpoints.inspect_endpoint(found, name)
            default_mark = " [default]" if name == first else ""
            state = "OK" if info.ok else "WARN"
            print(
                f"  [{state}] {info.name}{default_mark}: {info.protocol} "
                f"model={info.model} effort={info.effort or 'default'} | {info.status}"
            )
        return

    entry = endpoints.endpoint(found, a.endpoint, a.model)
    effort = endpoints.resolve_effort(a.effort, entry)
    conv = Conversation(
        "",
        [conversation.user_turn([("请仅回复 OK。", False)])],
        a.endpoint,
        entry["model"],
    )
    reply = dispatch.send(
        entry,
        conv,
        effort,
        search=False,
        advance=False,
        on_retry=log_retry,
    )
    if reply.refusal:
        raise SystemExit(
            f"{a.endpoint}（{entry['model']}）连通性检查被拒答：{reply.refusal}"
        )
    preview = " ".join(reply.text.split())[:80]
    print(
        f"[OK] {a.endpoint} ({entry['protocol']} {entry['model']} effort={effort or 'default'}) "
        f"reply={preview!r} | {replies.usage_line(reply.usage)}"
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="模拟目标读者阅读材料、汇总测试结果，并与读者或外部模型开展多轮对话。"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("split", help="将待测材料切分为带编号的单元并保存为 units.json")
    s.add_argument("text", help="待切分的材料文件路径")
    s.add_argument("--out", required=True, help="输出 units.json 文件路径")

    r = sub.add_parser(
        "read", help="由模型扮演指定读者受控阅读材料并保存结果与读者会话"
    )
    r.add_argument("--units", required=True, help="split 生成的 units.json 路径")
    r.add_argument("--key", help="预设答案与定向开放题文件 key.json 的路径")
    r.add_argument(
        "--persona",
        action="append",
        required=True,
        help="读者人设文件路径，传入多个文件时可多次指定并按顺序拼接为同一位读者的系统指令（不设人设传 none）；建议以“你是……”开头",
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
        help=(
            f"读者报告的字段；不写本参数时使用所选模式的全部字段（whole：{' '.join(FIELDS_OF['whole'])}；"
            f"incremental 与 notes：{' '.join(FIELDS_OF['incremental'])}；restatement 由读者在阅读结束后单独用一轮复述）；"
            "通读模式传入 --fields 而不跟字段名时，读者仅回答阅读后的问题；"
            "笔记模式在此情形下仍逐单元记录笔记并在阅读后回答问题；递增模式至少须选一个逐单元报告的字段"
        ),
    )
    _add_model_args(
        r,
        endpoint_required=True,
        endpoint_help="配置文件 endpoints 中的接口名称",
        model_help="临时改用 --endpoint 所选接口上的其他模型；未指定时沿用配置中的 model",
        effort_help="临时覆盖 --endpoint 所选接口在配置中的推理强度；设为 default 表示不传思考参数",
    )
    r.add_argument(
        "--out-dir",
        required=True,
        help="保存测试结果与读者会话文件的目录；目录中已存在同模式与同模型的结果文件时报错退出",
    )
    r.add_argument(
        "--notes-cap",
        type=int,
        default=None,
        help=f"仅 notes 模式：保留的笔记条数上限（默认 {DEFAULT_NOTES_CAP}）",
    )
    r.add_argument(
        "--lookback",
        type=int,
        default=None,
        help=f"仅 notes 模式：阅读每个单元时允许申请查阅的已读单元数上限（默认 {DEFAULT_LOOKBACK}）",
    )

    p = sub.add_parser(
        "report", help="汇总受控阅读结果并对照可选的 key.json 输出待判分项"
    )
    p.add_argument("runs", nargs="+", help="一个或多个结果 JSON 文件路径")
    p.add_argument("--key", help="预设答案与定向开放题文件 key.json 的路径")

    c = sub.add_parser(
        "chat",
        help="续接已有读者会话（追问、讨论或引入规则审校），或新建一条对话",
    )
    _add_model_args(
        c,
        endpoint_required=False,
        endpoint_help="配置文件 endpoints 中的接口名称；未指定时，新对话使用 endpoints 中的第一个接口，续接对话沿用原接口；传入时切换并写入会话记录",
        model_help="使用的模型名；未指定时，新对话或切换 --endpoint 时使用接口配置中的 model，同接口续接沿用原模型；传入时切换并写入会话记录",
        effort_help="推理强度；未指定时，新对话或切换 --endpoint 时使用接口配置中的 effort，同接口续接沿用原强度；设为 default 表示不传思考参数；传入时更新并写入会话记录",
    )
    c.add_argument(
        "--search",
        action="store_true",
        help="本轮启用联网搜索（配置中 search 为 false 的接口始终不启用）",
    )
    c.add_argument(
        "--persona",
        action="append",
        help="人设文件路径，传入多个文件时可多次指定并按顺序拼接为系统指令（不设人设传 none）；传入本参数表示新建对话（要求对话文件尚不存在），省略表示续接已有对话",
    )
    c.add_argument(
        "--rule",
        action="append",
        help="规则文件路径，传入多个文件时可多次指定（如 rules/style.md、rules/consult.md）；不进入系统指令，附在当轮消息中自当轮起生效",
    )
    c.add_argument(
        "session",
        help="对话记录 JSON 文件路径（新建时须不存在，续接时须已存在）",
    )
    c.add_argument("message", help="本轮发送的消息正文文件路径")
    c.add_argument(
        "attachments",
        nargs="*",
        help="随消息发送的附件路径；可按 UTF-8 解码的文件直接作为文本发送，其余文件按扩展名判断类型",
    )

    chk = sub.add_parser(
        "check",
        help="检查模型接口配置；指定 --endpoint 时发送一次最简请求验证连通性",
    )
    _add_model_args(
        chk,
        endpoint_required=False,
        endpoint_help="要验证连通性的接口名称；省略时仅校验配置并检查各接口本地前置条件",
        model_help="仅与 --endpoint 同用：临时改用该接口上的其他模型验证连通性",
        effort_help="仅与 --endpoint 同用：临时覆盖推理强度；设为 default 表示不传思考参数",
    )
    return ap


def main() -> None:
    a = build_parser().parse_args()
    match a.cmd:
        case "split":
            cmd_split(a)
        case "read":
            cmd_read(a)
        case "report":
            cmd_report(a)
        case "chat":
            cmd_chat(a)
        case "check":
            cmd_check(a)
        case _:
            raise AssertionError(f"未知子命令：{a.cmd!r}")


if __name__ == "__main__":
    main()
