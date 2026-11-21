"""Turns sent through Claude Code CLI (claude) in non-interactive stream-json mode, locally or on a remote host over SSH.

claude keeps each session itself and snapshots the system prompt on the first turn (--system-prompt-snapshot defaults to
on). Each continued turn resumes the previous session with --fork-session and a fresh UUID, so a failed attempt never
mutates the saved session and every Turn.raw points to an immutable session snapshot.

User turns go on stdin as a stream-json message carrying standard Anthropic content blocks (text, base64 image, base64
PDF), so files need not be staged onto the remote host. Both local and remote runs execute in a dedicated empty private
directory outside any git repository; over SSH, all variable arguments and the system prompt travel on stdin through a
fixed POSIX sh bootstrap so nothing hits Windows' 32 KB CreateProcess limit or login-shell quoting quirks.
"""

import base64
import datetime
import json
import os
import shlex
import shutil
import sys
import tempfile
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import cli
from endpoints import Entry
from streams import RETRY_STATUSES, Body, Event, Gone, Reply, Retryable, Truncated

SSH_OPTIONS = (
    "-T",
    "-o",
    "BatchMode=yes",
    "-o",
    "ConnectTimeout=15",
    "-o",
    "ServerAliveInterval=30",
    "-o",
    "ServerAliveCountMax=6",
)

# Fixed pure-ASCII POSIX sh script with neither single quotes nor backslashes, so `sh -c '<script>'` passes verbatim
# through sh, bash, dash, zsh and fish. Line 1 of stdin is base64(shlex.join(claude_args)); line 2 is base64(system
# prompt) or empty; line 3 is the stream-json user message passed directly to claude's stdin.
REMOTE_BOOTSTRAP = "\n".join(
    (
        "IFS= read -r a || exit 70",
        "IFS= read -r s || exit 70",
        'd="${XDG_CACHE_HOME:-$HOME/.cache}/reader-testing/claude"',
        'mkdir -p "$d" || exit 72',
        'chmod 700 "$d" || exit 72',
        'cd "$d" || exit 72',
        "p=$(pwd -P)",
        "while :; do",
        '  [ -e "$p/.git" ] && exit 73',
        '  [ "$p" = "/" ] && break',
        '  p=$(dirname "$p")',
        "done",
        '[ -z "$(ls -A "$d")" ] || exit 74',
        "f=",
        'c() { [ -n "$f" ] && rm -f "$f"; }',
        "trap c EXIT",
        'trap "exit 129" HUP',
        'trap "exit 130" INT',
        'trap "exit 143" TERM',
        'cmd=$(printf %s "$a" | base64 -d) || exit 70',
        'eval "set -- $cmd"',
        'if [ -n "$s" ]; then',
        "  f=$(mktemp) || exit 71",
        '  printf %s "$s" | base64 -d > "$f" || exit 71',
        '  set -- "$@" --system-prompt-file "$f"',
        "fi",
        '"$@"',
    )
)

BOOTSTRAP_ERRORS = {
    70: "远程引导脚本未能从标准输入读取参数",
    71: "远程主机无法创建临时系统提示词文件",
    72: "远程主机无法创建或进入私有工作目录",
    73: "远程工作目录位于 git 仓库内，不应在 git 仓库中运行 claude",
    74: "远程工作目录非空，请清空该目录后再运行 claude-cli 接口",
}

SSH_PERMANENT_MARKERS = (
    "permission denied",
    "host key verification failed",
    "could not resolve hostname",
    "name or service not known",
    "no such identity",
    "bad configuration option",
    "authentication failed",
    "too many authentication failures",
)

RETRYABLE_ERRORS = frozenset({"overloaded", "server_error"})


@dataclass(frozen=True, slots=True)
class Request:
    """One turn for Claude Code CLI: the session to fork-resume (or None for a new session), the system instruction for
    a new session, the Anthropic content blocks of the user message, whether web search is enabled, and an optional JSON
    schema."""

    session: str | None
    instruction: str
    content: list[Body]
    search: bool
    schema: Body | None = None


def _local_workdir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir())
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    workdir = (base / "reader-testing" / "claude").resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    if sys.platform != "win32":
        workdir.chmod(0o700)
        getuid = getattr(os, "getuid", None)
        if getuid is not None and workdir.stat().st_uid != getuid():
            raise RuntimeError(f"工作目录 {workdir} 不属于当前用户。")
    cli.outside_repositories(workdir, "工作目录")
    if any(workdir.iterdir()):
        raise RuntimeError(
            f"工作目录 {workdir} 非空；请清空该目录后再运行 claude-cli 接口。"
        )
    return workdir


def claude_args(
    entry: Entry,
    request: Request,
    effort: str | None,
    new_session: str,
    *,
    program: str,
    system_prompt_file: Path | None = None,
) -> list[str]:
    """The claude CLI invocation for one turn."""
    args = [
        program,
        "-p",
        "--safe-mode",
        "--disable-slash-commands",
        "--strict-mcp-config",
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--verbose",
        "--permission-mode",
        "dontAsk",
        "--model",
        entry["model"],
    ]
    if effort:
        args += ["--effort", effort]
    if request.search:
        args += [
            "--tools",
            "WebSearch,WebFetch",
            "--allowedTools",
            "WebSearch,WebFetch",
        ]
    else:
        args += ["--tools", ""]
    if request.schema:
        args += ["--json-schema", json.dumps(request.schema, ensure_ascii=False)]
    if request.session:
        args += [
            "--resume",
            request.session,
            "--fork-session",
            "--session-id",
            new_session,
        ]
    else:
        args += ["--session-id", new_session]
        if system_prompt_file is not None:
            args += ["--system-prompt-file", str(system_prompt_file)]
    return args


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def run(
    entry: Entry,
    request: Request,
    effort: str | None,
    on_start: Callable[[str], None] | None = None,
) -> Reply:
    """Runs claude for one turn, locally or over SSH when entry names an 'ssh' destination."""
    new_session = str(uuid.uuid4())
    payload = json.dumps(
        {"type": "user", "message": {"role": "user", "content": request.content}},
        ensure_ascii=False,
    )
    wanted = entry.get("program") or "claude"
    ssh_dest = entry.get("ssh")

    def on_event(event: Event) -> None:
        if (
            on_start
            and not request.session
            and event.get("type") == "system"
            and event.get("subtype") == "init"
            and isinstance(started := event.get("session_id"), str)
        ):
            on_start(f"claude session {started}")

    if ssh_dest:
        if not (ssh_bin := shutil.which("ssh")):
            raise RuntimeError(
                "未找到 ssh 命令。请确认系统已安装 OpenSSH 客户端并加入 PATH。"
            )
        remote_args = claude_args(entry, request, effort, new_session, program=wanted)
        args_line = _b64(shlex.join(remote_args))
        sys_line = (
            _b64(request.instruction)
            if (not request.session and request.instruction)
            else ""
        )
        events, code, errors = cli.run_stream(
            [ssh_bin, *SSH_OPTIONS, ssh_dest, f"sh -c '{REMOTE_BOOTSTRAP}'"],
            f"{args_line}\n{sys_line}\n{payload}\n",
            on_event=on_event,
        )
        return _reply(events, request, code, errors, ssh_dest=ssh_dest, program=wanted)

    if not (program := shutil.which(wanted)):
        raise RuntimeError(
            f"未找到 {wanted} 命令。请确认已安装 Claude Code CLI，且所在目录已加入 PATH。"
        )
    workdir = _local_workdir()
    with tempfile.TemporaryDirectory(prefix="reader-testing-claude-") as folder:
        prompt_file: Path | None = None
        if not request.session and request.instruction:
            prompt_file = Path(folder, "system.txt")
            prompt_file.write_text(request.instruction)
        args = claude_args(
            entry,
            request,
            effort,
            new_session,
            program=program,
            system_prompt_file=prompt_file,
        )
        events, code, errors = cli.run_stream(
            args,
            payload + "\n",
            cwd=workdir,
            on_event=on_event,
        )
    return _reply(events, request, code, errors, ssh_dest=None, program=wanted)


def _format_reset(resets_at: Any) -> str:
    if not isinstance(resets_at, (int, float)):
        return ""
    when = datetime.datetime.fromtimestamp(resets_at, tz=datetime.timezone.utc)
    return f"（额度重置时间：{when.isoformat()}）"


def _no_result_error(
    events: list[Event], code: int, errors: str, ssh_dest: str | None, program: str
) -> Exception:
    stderr_tail = cli.tail(errors)
    if ssh_dest and code in BOOTSTRAP_ERRORS:
        suffix = f"；标准错误输出：{stderr_tail}" if stderr_tail else ""
        return RuntimeError(f"ssh {ssh_dest}：{BOOTSTRAP_ERRORS[code]}{suffix}")
    if code == 127:
        where = f"远程主机 {ssh_dest} 上" if ssh_dest else ""
        return RuntimeError(
            f"{where}未找到 {program} 命令（退出码 127）；可在配置中用 program 指定路径。标准错误输出：{stderr_tail}"
        )
    if ssh_dest and code == 255:
        lower = errors.lower()
        if any(marker in lower for marker in SSH_PERMANENT_MARKERS):
            return RuntimeError(f"ssh {ssh_dest} 连接失败：{stderr_tail}")
        return Retryable(f"ssh {ssh_dest} 连接中断（退出码 255）：{stderr_tail}")
    if any(e.get("type") == "system" and e.get("subtype") == "init" for e in events):
        return Retryable(
            f"claude 进程在返回结果前中断（退出码 {code}）；标准错误输出：{stderr_tail}"
        )
    return RuntimeError(
        f"claude 未返回结果（退出码 {code}）；标准错误输出：{stderr_tail}"
    )


def _reply(
    events: list[Event],
    request: Request,
    code: int,
    errors: str,
    *,
    ssh_dest: str | None,
    program: str,
) -> Reply:
    result: dict[str, Any] | None = next(
        (e for e in reversed(events) if e.get("type") == "result"), None
    )
    if result is None:
        raise _no_result_error(events, code, errors, ssh_dest, program)

    cli_version: str | None = None
    resets_at: Any = None
    assistant_error: str | None = None
    stop_details: dict[str, Any] | None = None
    searches = 0
    thinking_parts: list[str] = []

    for event in events:
        kind = event.get("type")
        if kind == "system" and event.get("subtype") == "init":
            if isinstance(ver := event.get("claude_code_version"), str):
                cli_version = ver
        elif kind == "rate_limit_event":
            info: dict[str, Any] = event.get("rate_limit_info") or {}
            if info.get("resetsAt") is not None:
                resets_at = info["resetsAt"]
        elif kind == "assistant":
            if isinstance(err := event.get("error"), str):
                assistant_error = err
            message: dict[str, Any] = event.get("message") or {}
            if isinstance(details := message.get("stop_details"), dict):
                stop_details = cast(dict[str, Any], details)
            blocks: list[Any] = message.get("content") or []
            for raw_block in blocks:
                if not isinstance(raw_block, dict):
                    continue
                block = cast(dict[str, Any], raw_block)
                btype = block.get("type")
                if (
                    btype == "thinking"
                    and isinstance(t := block.get("thinking"), str)
                    and t
                ):
                    thinking_parts.append(t)
                elif btype == "tool_use" and block.get("name") == "WebSearch":
                    searches += 1
                elif btype == "server_tool_use" and block.get("name") == "web_search":
                    searches += 1

    stop_reason = result.get("stop_reason")
    api_status = result.get("api_error_status")
    result_errors: list[str] = [
        str(x) for x in (result.get("errors") or ()) if x is not None
    ]
    result_text = str(result.get("result") or "")

    if result.get("is_error"):
        combined = (
            "；".join(result_errors)
            or result_text
            or str(result.get("subtype") or "unknown")
        )
        if request.session and "no conversation found" in combined.lower():
            raise Gone(f"claude 中未找到会话 {request.session}")
        if assistant_error == "max_output_tokens" or stop_reason == "max_tokens":
            raise Truncated(combined)
        if assistant_error == "rate_limit":
            raise RuntimeError(
                f"claude 触发速率或额度限制：{combined}{_format_reset(resets_at)}"
            )
        if assistant_error in RETRYABLE_ERRORS or (
            isinstance(api_status, int)
            and api_status in RETRY_STATUSES
            and api_status != 429
        ):
            raise Retryable(f"claude：{combined}")
        stderr_tail = cli.tail(errors)
        suffix = f"；标准错误输出：{stderr_tail}" if stderr_tail else ""
        raise RuntimeError(f"claude：{combined}{suffix}")

    if stop_reason == "max_tokens" or assistant_error == "max_output_tokens":
        raise Truncated("stop_reason max_tokens")

    session_meta: dict[str, Any] = {"session_id": result["session_id"]}
    if cli_version:
        session_meta["version"] = cli_version
    usage: dict[str, Any] = result.get("usage") or {}
    thinking = "\n\n".join(thinking_parts)

    if stop_reason == "refusal":
        category = str((stop_details or {}).get("category") or "unnamed")
        return Reply(
            "",
            usage,
            refusal=category,
            searches=searches,
            raw=(session_meta,),
            thinking=thinking,
        )

    if request.schema:
        if "structured_output" not in result or result["structured_output"] is None:
            raise RuntimeError(
                f"claude 本轮未返回结构化 JSON 输出；回答开头：{result_text[:200]!r}"
            )
        text = json.dumps(result["structured_output"], ensure_ascii=False)
    else:
        text = result_text
        if not text:
            raise RuntimeError(
                f"claude 返回的回答缺少正文；标准错误输出：{cli.tail(errors)}"
            )

    return Reply(
        text,
        usage,
        searches=searches,
        raw=(session_meta,),
        thinking=thinking,
    )
