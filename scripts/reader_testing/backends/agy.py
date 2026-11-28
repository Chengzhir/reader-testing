"""Turns sent through the local Antigravity CLI (agy) in its documented headless mode: one agy run per turn, the
prompt as one stream-json message on stdin, the answer read from the stream-json events on stdout.

agy keeps each conversation itself, under the id the run that creates it reports. The system instruction and the tools
of a conversation are fixed when it is created: the instruction is the body of a custom agent file in the working
directory of that run, whose frontmatter leaves out the user's own skills, rules, plugins and MCP servers
(inheritCustomizations) and agy's default prompt sections and tools (excludeDefaultComponents). Every run starts in a
new directory under the system temp directory and takes the turn's files there, the only files the model can open:
agy treats the whole repository around its working directory as the workspace, so the directory must lie in none.
"""

import json
import shutil
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reader_testing.backends import cli
from reader_testing.conversation import Conversation
from reader_testing.conversation import Piece as ConvPiece
from reader_testing.conversation import utf8
from reader_testing.endpoints import Entry
from reader_testing.replies import Body, Event, Gone, Reply, Retryable

AGENT = "reader-testing"
# Where a file stands in the message, and what a turn that asks for a JSON schema ends with.
FILE = "（文件路径：{path}，请先用 view_file 查看）"
FINISH = "\n\n请调用 finish 工具提交回答，将要输出的 JSON 对象直接作为工具参数传入。"
# A piece of the message: text, or a file the model opens with view_file.
type Piece = str | Path


@dataclass(frozen=True, slots=True)
class Request:
    """One turn for agy: the conversation it continues, or for a new conversation its instruction; the tools the turn
    needs, which a continued conversation already has; and the message."""

    conversation: str | None
    instruction: str
    tools: tuple[str, ...]
    pieces: Sequence[Piece]
    schema: Body | None = None


def tools(searchable: bool) -> tuple[str, ...]:
    """The tools of a conversation: files to open, search (when the endpoint allows it), and finish, through which agy
    takes an answer in a JSON schema."""
    return (
        "view_file",
        *(("search_web",) if searchable else ()),
        "finish",
    )


def _pieces(pieces: Sequence[ConvPiece]) -> list[Piece]:
    """Pieces as agy takes them: text, with a file of UTF-8 text as its text and any other file as a path to open."""
    out: list[Piece] = []
    for piece in pieces:
        if isinstance(piece, str):
            out.append(piece)
        elif (text := utf8(Path(piece.path).read_bytes())) is not None:
            out.append(text)
        else:
            out.append(Path(piece.path))
    return out


def request(
    entry: Entry, conv: Conversation, search: bool, schema: Body | None
) -> Request:
    """The last user turn for agy. A conversation keeps the tools it was created with, so every new conversation gets
    view_file, search_web (whenever the endpoint can search), and finish so later turns keep reusing the same
    conversation and cache; a turn that needs a tool an older conversation lacks fails fast instead of silently
    rebuilding."""
    searchable = entry.get("search", True)
    split = cli.hosted(entry, conv)
    pieces = _pieces(split.message)
    if split.held is None:
        return Request(
            None,
            split.instruction,
            tools(searchable),
            pieces,
            schema,
        )
    needed = (
        "view_file",
        *(("search_web",) if (search and searchable) else ()),
        *(("finish",) if schema is not None else ()),
    )
    if missing := [tool for tool in needed if tool not in split.held["tools"]]:
        raise RuntimeError(
            f"本轮需要 {'、'.join(missing)} 工具，但 agy 对话 {split.held['conversation_id']} 创建时未启用上述工具；"
            "agy 对话的工具在创建时确定，请新建对话重新开始。"
        )
    return Request(
        split.held["conversation_id"],
        "",
        tuple(split.held["tools"]),
        pieces,
        schema,
    )


def _agent(req: Request) -> str:
    listed = "\n".join(f"  - {tool}" for tool in req.tools)
    return (
        f"---\nname: {AGENT}\ndescription: Conversation from the reader-testing skill.\ntools:\n{listed}\nmainAgent: true\nsubagent: false\n"
        f"inheritCustomizations: false\nexcludeDefaultComponents: true\n---\n{req.instruction}\n"
    )


def _outside_repositories(workspace: Path) -> None:
    cli.outside_repositories(
        workspace,
        "临时目录",
        "agy 会将整个仓库当作工作区，使模型能够读取其中的文件。"
        "请将临时目录（Python 依次读取环境变量 TMPDIR、TEMP、TMP）指向仓库以外的目录后重试。",
    )


def _message(req: Request, workspace: Path) -> str:
    """The message, each file copied into the workspace under its own name and named by its absolute path; agy's input
    takes text only."""
    text, copies = "", 0
    for piece in req.pieces:
        if isinstance(piece, str):
            text += piece
            continue
        copies += 1
        target = workspace / "files" / str(copies) / piece.name
        target.parent.mkdir(parents=True)
        shutil.copyfile(piece, target)
        text += FILE.format(path=target)
    if req.schema:
        text += FINISH
    return text


def command(
    entry: Entry, req: Request, effort: str | None, workspace: Path
) -> list[str]:
    wanted = entry.get("program") or "agy"
    if not (program := shutil.which(wanted)):
        raise RuntimeError(
            f"未找到 {wanted} 命令。请确认已安装 Antigravity CLI，且所在目录已加入 PATH。"
        )
    args = [
        program,
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--disable-slash-commands",
        "--model",
        entry["model"],
    ]
    if effort:
        args += ["--effort", effort]
    if req.conversation:
        # A continued conversation keeps the workspace it was created in; the directory of this run is added to it.
        args += ["--conversation", req.conversation, "--add-dir", str(workspace)]
    else:
        args += ["--agent", AGENT]
    if req.schema:
        args += ["--json-schema", json.dumps(req.schema, ensure_ascii=False)]
    return args


def run(
    entry: Entry,
    req: Request,
    effort: str | None,
    on_start: Callable[[str], None] | None = None,
) -> Reply:
    """Runs agy for one turn. A conversation agy no longer has is replaced by a new one, which agy reports with another
    id; that raises Gone before the model answers, so the turns can go as text instead.
    """
    with tempfile.TemporaryDirectory(prefix="reader-testing-agy-") as folder:
        workspace = Path(folder)
        _outside_repositories(workspace)
        if not req.conversation:
            (workspace / ".agents" / "agents").mkdir(parents=True)
            (workspace / ".agents" / "agents" / f"{AGENT}.md").write_text(_agent(req))
        line = json.dumps(
            {"event": "user", "message": {"content": _message(req, workspace)}},
            ensure_ascii=False,
        )

        def on_event(event: Event) -> None:
            if event.get("event") == "init":
                started: str = event["conversation_id"]
                if req.conversation and started != req.conversation:
                    raise Gone(f"agy 中未找到对话 {req.conversation}")
                if on_start and not req.conversation:
                    on_start(f"agy conversation {started}")

        events, code, errors = cli.run_stream(
            command(entry, req, effort, workspace),
            line + "\n",
            cwd=workspace,
            on_event=on_event,
        )
        return _reply(events, req, code, errors)


def _reply(events: list[Event], req: Request, code: int, errors: str) -> Reply:
    result: dict[str, Any] | None = next(
        (e["result"] for e in events if e.get("event") == "result"), None
    )
    if result is None:
        raise RuntimeError(
            f"agy 未返回结果（退出码 {code}）；标准错误输出：{cli.tail(errors)}"
        )
    steps: list[dict[str, Any]] = [
        e["step_update"]
        for e in events
        if e.get("event") == "step_update" and e["step_update"].get("state") == "DONE"
    ]
    if result.get("status") != "SUCCESS":
        raise _failure(str(result.get("error") or result.get("status")), steps)
    searches = sum(step.get("tool_name") == "search_web" for step in steps)
    if req.schema:
        # A result keeps the structured output of an earlier turn when this one did not call finish.
        if not any(step.get("step_type") == "finish" for step in steps):
            raise RuntimeError(
                f"agy 本轮中模型未通过 finish 工具提交 JSON；回答开头：{str(result.get('response'))[:200]!r}"
            )
        text = json.dumps(result.get("structured_output"), ensure_ascii=False)
    elif any(step.get("step_type") == "finish" for step in steps):
        text = _without_finish(events).removesuffix("\n")
    else:
        text = str(result.get("response") or "").removesuffix("\n")
    if not text:
        raise RuntimeError(f"agy 返回的回答缺少正文；标准错误输出：{cli.tail(errors)}")
    conversation = {
        "conversation_id": result["conversation_id"],
        "tools": list(req.tools),
    }
    return Reply(
        text, (result.get("usage") or {},), searches=searches, raw=(conversation,)
    )


def _without_finish(events: list[Event]) -> str:
    """The answer of a turn that asked for no schema but that the model ended with finish anyway: agy gives the finish
    argument, a JSON object, as the text of the step that calls finish, and asks for a summary after it, which is the
    answer. The text of the steps is joined without that JSON."""
    texts: dict[int, str] = {}
    finishes: set[int] = set()
    for event in events:
        step: dict[str, Any] = event.get("step_update") or {}
        if not isinstance(index := step.get("step_index"), int):
            continue
        if step.get("step_type") == "agent_response":
            texts[index] = texts.get(index, "") + str(step.get("text_delta") or "")
        elif step.get("step_type") == "finish":
            finishes.add(index)
    return "".join(
        text
        for index, text in sorted(texts.items())
        if index + 1 not in finishes or not _is_json(text)
    )


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
    except json.JSONDecodeError:
        return False
    return True


def _failure(error: str, steps: list[dict[str, Any]]) -> Exception:
    """Whether a failed run is made again. agy checks the account over the network before it takes the turn, and a
    failed check leaves the conversation as it was. A run that failed once it had taken the turn, which agy has already
    retried by then, is made again in the same conversation, so what the provider has cached of the conversation
    still serves it; the conversation then holds the turn a second time."""
    detail = f"agy：{error}"
    if error.startswith("Eligibility check failed") or any(
        step.get("step_type") == "user_input" for step in steps
    ):
        return Retryable(detail)
    return RuntimeError(detail)
