"""Subprocess execution, workspace checks, and session history framing shared by CLI-hosted model backends."""

import errno
import json
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

from reader_testing.conversation import (
    Conversation,
    Piece,
    Turn,
    instructions,
    same_endpoint,
    turn_segments,
)
from reader_testing.endpoints import Entry
from reader_testing.replies import Event

# A caller with no console of its own would otherwise have Windows open a terminal window for the child process.
WINDOWLESS = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0

# What leads a message to a CLI backend that carries earlier turns or added instructions: the earlier turns of a new
# session, or the turns after the latest answer of a continued one; how to answer; the added instructions.
CLI_EARLIER = "<history> 中是此前的对话记录，仅作背景；"
CLI_LATER = "<history> 中补充了你上一次回答之后的对话记录，仅作背景；"
CLI_ANSWER = "请只针对 <current_turn> 中的内容作答，不要在回答中使用这些标签。"
CLI_ADDED = "<additional_instructions> 中是自本轮起生效的追加指令，请一并遵循"


@dataclass(frozen=True, slots=True)
class Hosted:
    """The CLI-agnostic view of one turn for a backend that keeps its own session: the latest saved session record of
    this endpoint (or None for a new session), the system instruction for a new session, and the turn's pieces with any
    intervening history and added instructions framed ahead of it."""

    held: dict[str, Any] | None
    instruction: str
    message: list[Piece]


def _turn_pieces(turn: Turn) -> list[Piece]:
    return [piece for piece, _ in turn_segments(turn)]


def cli_message(
    history: Sequence[Turn], current: Turn, added: str, later: bool
) -> list[Piece]:
    """The turn for a CLI backend: as it is, or framed after the earlier turns and the added instruction it goes with."""
    if not history and not added:
        return _turn_pieces(current)
    if history:
        lead = f"{CLI_LATER if later else CLI_EARLIER}{CLI_ANSWER}\n" + (
            f"{CLI_ADDED}。\n" if added else ""
        )
    else:
        lead = f"{CLI_ADDED}；{CLI_ANSWER}\n"
    out: list[Piece] = [lead, "\n"]
    if history:
        out.append("<history>\n")
        for n, turn in enumerate(history):
            if turn["role"] == "user":
                out += [
                    f'<turn index="{n // 2 + 1}">\n<user>\n',
                    *_turn_pieces(turn),
                    "\n</user>\n",
                ]
            else:
                thinking = (
                    f"<thinking>\n{thought}\n</thinking>\n"
                    if (thought := turn.get("thinking"))
                    else ""
                )
                out.append(
                    f"<your_response>\n{thinking}{turn['text']}\n</your_response>\n</turn>\n"
                )
        out.append("</history>\n\n")
    if added:
        out.append(
            f"<additional_instructions>\n{added}\n</additional_instructions>\n\n"
        )
    return [*out, "<current_turn>\n", *_turn_pieces(current), "\n</current_turn>"]


def hosted(entry: Entry, conv: Conversation) -> Hosted:
    """Splits a conversation at the endpoint's latest reusable answer for a CLI backend that keeps its own session."""
    *earlier, current = conv.turns
    reusable = [
        (i, raw)
        for i, t in enumerate(earlier)
        if t["role"] == "assistant"
        and same_endpoint(t, entry)
        and (raw := t.get("raw"))
    ]
    if not reusable:
        return Hosted(
            None,
            instructions(conv),
            cli_message(earlier, current, "", later=False),
        )
    last, raw = reusable[-1]
    held: dict[str, Any] = raw[0]
    later = earlier[last + 1 :]
    added = "\n\n".join(
        s
        for t in [*later, current]
        if t["role"] == "user" and (s := t.get("system", ""))
    )
    return Hosted(held, "", cli_message(later, current, added, later=True))


def outside_repositories(directory: Path, label: str, hint: str = "") -> None:
    """Raises when directory lies inside any git repository."""
    for folder in (directory, *directory.parents):
        if (folder / ".git").exists():
            raise RuntimeError(
                f"{label} {directory} 位于 git 仓库 {folder} 内，不应在 git 仓库中运行 CLI。{hint}"
            )


def tail(stderr: str, limit: int = 1500) -> str:
    return stderr.strip()[-limit:]


def _feed(pipe: IO[bytes], data: bytes) -> None:
    """Writes stdin while stdout is read, so neither side waits on a full pipe.

    A child that exits or closes stdin early causes BrokenPipeError on POSIX and EINVAL on Windows (CPython
    bpo-19612/bpo-30418); ignoring those lets the caller report the child's exit code and stderr instead.
    """
    try:
        try:
            pipe.write(data)
        finally:
            pipe.close()
    except BrokenPipeError:
        pass
    except OSError as e:
        if e.errno != errno.EINVAL:
            raise


def run_stream(
    args: Sequence[str],
    stdin_text: str,
    *,
    cwd: Path | None = None,
    on_event: Callable[[Event], None] | None = None,
) -> tuple[list[Event], int, str]:
    """Runs a CLI command with UTF-8 LF-delimited stdin_text and reads JSON events (lines starting with '{') from stdout.

    Binary pipes keep LF line endings intact on Windows (preventing CRLF from breaking remote POSIX sh `read -r`).
    stdin is written in a background thread so large payloads cannot deadlock with stdout; stderr is collected in a
    temporary file so the child never blocks on a full stderr pipe. Any exception from on_event or reading kills the
    child before re-raising.
    """
    with (
        tempfile.TemporaryFile("w+", encoding="utf-8") as errors,
        subprocess.Popen(
            list(args),
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
            creationflags=WINDOWLESS,
        ) as process,
    ):
        assert process.stdin and process.stdout
        feeder = threading.Thread(
            target=_feed, args=(process.stdin, stdin_text.encode("utf-8")), daemon=True
        )
        events: list[Event] = []
        try:
            feeder.start()
            for raw_line in process.stdout:
                if not raw_line.startswith(b"{"):
                    continue
                event: Event = json.loads(raw_line.decode("utf-8"))
                events.append(event)
                if on_event:
                    on_event(event)
        except BaseException:
            process.kill()
            raise
        finally:
            process.wait()
            feeder.join()
        errors.seek(0)
        return events, process.returncode, errors.read()
