"""Turns sent through Claude Code CLI (claude) in non-interactive stream-json mode, locally or on a remote host over SSH.

claude keeps each session itself and snapshots the system prompt on the first turn (--system-prompt-snapshot defaults to
on). Each continued turn resumes the previous session with --fork-session and a fresh UUID, so a failed attempt never
mutates the saved session and every Turn.raw points to an immutable session snapshot.

User turns go on stdin as a stream-json message carrying standard Anthropic content blocks (text, base64 image, base64
PDF), so files need not be staged onto the remote host. Both local and remote runs execute in a dedicated directory
outside any git repository; over SSH, all variable arguments and the system prompt travel on stdin through a fixed
POSIX sh bootstrap so nothing hits Windows' 32 KB CreateProcess limit or login-shell quoting quirks.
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
from typing import Any

from reader_testing.backends import cli, wire
from reader_testing.conversation import Conversation, merged
from reader_testing.endpoints import Entry
from reader_testing.replies import (
    RETRY_STATUSES,
    Body,
    Event,
    Gone,
    Reply,
    Retryable,
    Truncated,
)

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

# Exit code reserved by REMOTE_BOOTSTRAP so bootstrap failures stay distinct from claude's own exit codes (e.g. 127).
BOOTSTRAP_EXIT = 70

# Fixed pure-ASCII POSIX sh script with neither single quotes nor backslashes, so `sh -c '<script>'` passes verbatim
# through sh, bash, dash, zsh and fish. Line 1 of stdin is base64(shlex.join(claude_args)); line 2 is base64(system
# prompt) or empty; line 3 is the stream-json user message passed directly to claude's stdin.
REMOTE_BOOTSTRAP = "\n".join(
    (
        f"IFS= read -r a || exit {BOOTSTRAP_EXIT}",
        f"IFS= read -r s || exit {BOOTSTRAP_EXIT}",
        'd="${XDG_CACHE_HOME:-$HOME/.cache}/reader-testing/claude"',
        f'mkdir -p "$d" && cd "$d" || exit {BOOTSTRAP_EXIT}',
        "p=$(pwd -P)",
        "while :; do",
        f'  if [ -e "$p/.git" ]; then echo "reader-testing: workdir $p is inside a git repository" >&2; exit {BOOTSTRAP_EXIT}; fi',
        '  [ "$p" = "/" ] && break',
        '  p=$(dirname "$p")',
        "done",
        "f=",
        'c() { [ -n "$f" ] && rm -f "$f"; }',
        "trap c EXIT",
        'trap "exit 129" HUP',
        'trap "exit 130" INT',
        'trap "exit 143" TERM',
        f'cmd=$(printf %s "$a" | base64 -d) || exit {BOOTSTRAP_EXIT}',
        'eval "set -- $cmd"',
        'if [ -n "$s" ]; then',
        f"  f=$(mktemp) || exit {BOOTSTRAP_EXIT}",
        f'  printf %s "$s" | base64 -d > "$f" || exit {BOOTSTRAP_EXIT}',
        '  set -- "$@" --system-prompt-file "$f"',
        "fi",
        '"$@"',
    )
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


@dataclass(frozen=True, slots=True)
class _Summary:
    version: str | None
    resets_at: int | float | None
    assistant_error: str | None
    stop_details: dict[str, Any] | None
    searches: int
    thinking: str


def request(
    entry: Entry, conv: Conversation, search: bool, schema: Body | None
) -> Request:
    """The last user turn for Claude Code CLI: inline Anthropic content blocks and per-turn web search toggle."""
    split = cli.hosted(entry, conv)
    content = [
        wire.part(piece, "anthropic")
        for piece, _ in merged((p, False) for p in split.message)
    ]
    return Request(
        split.held["session_id"] if split.held is not None else None,
        split.instruction,
        content,
        search and entry.get("search", True),
        schema,
    )


def _local_workdir() -> Path:
    base = (
        Path(os.environ["LOCALAPPDATA"])
        if sys.platform == "win32"
        else Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    )
    workdir = (base / "reader-testing" / "claude").resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    cli.outside_repositories(workdir, "工作目录")
    return workdir


def claude_args(
    entry: Entry,
    req: Request,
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
    if req.search:
        args += [
            "--tools",
            "WebSearch,WebFetch",
            "--allowedTools",
            "WebSearch,WebFetch",
        ]
    else:
        args += ["--tools", ""]
    if req.schema:
        args += ["--json-schema", json.dumps(req.schema, ensure_ascii=False)]
    if req.session:
        args += [
            "--resume",
            req.session,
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
    req: Request,
    effort: str | None,
    on_start: Callable[[str], None] | None = None,
) -> Reply:
    """Runs claude for one turn, locally or over SSH when entry names an 'ssh' destination."""
    new_session = str(uuid.uuid4())
    payload = json.dumps(
        {"type": "user", "message": {"role": "user", "content": req.content}},
        ensure_ascii=False,
    )
    wanted = entry.get("program") or "claude"
    ssh_dest = entry.get("ssh")

    def on_event(event: Event) -> None:
        if (
            on_start
            and not req.session
            and event.get("type") == "system"
            and event.get("subtype") == "init"
        ):
            on_start(f"claude session {event['session_id']}")

    if ssh_dest:
        if not (ssh_bin := shutil.which("ssh")):
            raise RuntimeError(
                "未找到 ssh 命令。请确认系统已安装 OpenSSH 客户端并加入 PATH。"
            )
        remote_args = claude_args(entry, req, effort, new_session, program=wanted)
        args_line = _b64(shlex.join(remote_args))
        sys_line = _b64(req.instruction) if req.instruction else ""
        events, code, errors = cli.run_stream(
            [ssh_bin, *SSH_OPTIONS, ssh_dest, f"sh -c '{REMOTE_BOOTSTRAP}'"],
            f"{args_line}\n{sys_line}\n{payload}\n",
            on_event=on_event,
        )
        return _reply(events, req, code, errors, ssh_dest=ssh_dest, program=wanted)

    if not (program := shutil.which(wanted)):
        raise RuntimeError(
            f"未找到 {wanted} 命令。请确认已安装 Claude Code CLI，且所在目录已加入 PATH。"
        )
    workdir = _local_workdir()
    with tempfile.TemporaryDirectory(prefix="reader-testing-claude-") as folder:
        prompt_file: Path | None = None
        if req.instruction:
            prompt_file = Path(folder, "system.txt")
            prompt_file.write_text(req.instruction)
        args = claude_args(
            entry,
            req,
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
    return _reply(events, req, code, errors, ssh_dest=None, program=wanted)


def _format_reset(resets_at: int | float | None) -> str:
    if resets_at is None:
        return ""
    when = datetime.datetime.fromtimestamp(resets_at, tz=datetime.timezone.utc)
    return f"（额度重置时间：{when.isoformat()}）"


def _scan(events: list[Event]) -> _Summary:
    version: str | None = None
    resets_at: int | float | None = None
    assistant_error: str | None = None
    stop_details: dict[str, Any] | None = None
    searches = 0
    thinking_parts: list[str] = []

    for event in events:
        match event:
            case {"type": "system", "subtype": "init"}:
                version = event.get("claude_code_version")
            case {"type": "rate_limit_event", "rate_limit_info": info}:
                if (reset := info.get("resetsAt")) is not None:
                    resets_at = reset
            case {"type": "assistant", "message": message}:
                if err := event.get("error"):
                    assistant_error = err
                if details := message.get("stop_details"):
                    stop_details = details
                blocks: list[dict[str, Any]] = message.get("content") or []
                for block in blocks:
                    btype = block.get("type")
                    if btype == "thinking" and (thought := block.get("thinking")):
                        thinking_parts.append(thought)
                    elif btype == "tool_use" and block.get("name") == "WebSearch":
                        searches += 1
            case _:
                pass

    return _Summary(
        version=version,
        resets_at=resets_at,
        assistant_error=assistant_error,
        stop_details=stop_details,
        searches=searches,
        thinking="\n\n".join(thinking_parts),
    )


def _no_result_error(
    events: list[Event], code: int, errors: str, ssh_dest: str | None, program: str
) -> Exception:
    stderr_tail = cli.tail(errors)
    if ssh_dest and not events and code == BOOTSTRAP_EXIT:
        return RuntimeError(
            f"ssh {ssh_dest}：远程引导脚本失败；标准错误输出：{stderr_tail}"
        )
    if code == 127:
        where = f"远程主机 {ssh_dest} 上" if ssh_dest else ""
        return RuntimeError(
            f"{where}未找到 {program} 命令（退出码 127）；可在配置中用 program 指定路径。标准错误输出：{stderr_tail}"
        )
    if any(e.get("type") == "system" and e.get("subtype") == "init" for e in events):
        return Retryable(
            f"claude 进程在返回结果前中断（退出码 {code}）；标准错误输出：{stderr_tail}"
        )
    if ssh_dest and code == 255:
        return RuntimeError(f"ssh {ssh_dest} 连接失败（退出码 255）：{stderr_tail}")
    return RuntimeError(
        f"claude 未返回结果（退出码 {code}）；标准错误输出：{stderr_tail}"
    )


def _reply(
    events: list[Event],
    req: Request,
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

    summary = _scan(events)
    stop_reason = result.get("stop_reason")
    api_status = result.get("api_error_status")
    result_errors: list[str] = result.get("errors") or []
    result_text = str(result.get("result") or "")
    combined = (
        "；".join(result_errors)
        or result_text
        or str(result.get("subtype") or "unknown")
    )

    if (
        result.get("is_error")
        and req.session
        and "no conversation found" in combined.lower()
    ):
        raise Gone(f"claude 中未找到会话 {req.session}")

    if summary.assistant_error == "max_output_tokens" or stop_reason == "max_tokens":
        raise Truncated(
            combined if result.get("is_error") else "stop_reason max_tokens"
        )

    if result.get("is_error"):
        if summary.assistant_error == "rate_limit":
            raise RuntimeError(
                f"claude 触发速率或额度限制：{combined}{_format_reset(summary.resets_at)}"
            )
        if summary.assistant_error in RETRYABLE_ERRORS or (
            isinstance(api_status, int)
            and api_status in RETRY_STATUSES
            and api_status != 429
        ):
            raise Retryable(f"claude：{combined}")
        stderr_tail = cli.tail(errors)
        suffix = f"；标准错误输出：{stderr_tail}" if stderr_tail else ""
        raise RuntimeError(f"claude：{combined}{suffix}")

    session_meta: dict[str, Any] = {"session_id": result["session_id"]}
    if summary.version:
        session_meta["version"] = summary.version
    usage: tuple[dict[str, Any], ...] = (result.get("usage") or {},)

    if stop_reason == "refusal":
        category = str((summary.stop_details or {}).get("category") or "unnamed")
        return Reply(
            "",
            usage,
            refusal=category,
            searches=summary.searches,
            raw=(session_meta,),
            thinking=summary.thinking,
        )

    if req.schema:
        if (structured := result.get("structured_output")) is None:
            raise RuntimeError(
                f"claude 本轮未返回结构化 JSON 输出；回答开头：{result_text[:200]!r}"
            )
        text = json.dumps(structured, ensure_ascii=False)
    else:
        text = result_text
        if not text:
            raise RuntimeError(
                f"claude 返回的回答缺少正文；标准错误输出：{cli.tail(errors)}"
            )

    return Reply(
        text,
        usage,
        searches=summary.searches,
        raw=(session_meta,),
        thinking=summary.thinking,
    )
