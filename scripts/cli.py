"""Subprocess execution and workspace checks shared by CLI-hosted model backends."""

import json
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

from streams import Event

# A caller with no console of its own would otherwise have Windows open a terminal window for the child process.
WINDOWLESS = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


def outside_repositories(directory: Path, label: str, hint: str = "") -> None:
    """Raises when directory lies inside any git repository."""
    for folder in (directory, *directory.parents):
        if (folder / ".git").exists():
            raise RuntimeError(
                f"{label} {directory} 位于 git 仓库 {folder} 内，不应在 git 仓库中运行 CLI。{hint}"
            )


def tail(stderr: str, limit: int = 1500) -> str:
    return stderr.strip()[-limit:]


def run_stream(
    args: Sequence[str],
    stdin_text: str,
    *,
    cwd: Path | None = None,
    on_event: Callable[[Event], None] | None = None,
) -> tuple[list[Event], int, str]:
    """Runs a CLI command with UTF-8 LF-delimited stdin_text and reads JSON events (lines starting with '{') from stdout.

    Binary pipes are used so Windows never translates '\\n' to '\\r\\n' on stdin (which breaks POSIX sh `read -r` over
    SSH). stderr is collected in a temporary file so the child never blocks on a full stderr pipe. Any exception from
    on_event or reading kills the child before re-raising.
    """
    with tempfile.TemporaryFile("w+", encoding="utf-8") as errors:
        process = subprocess.Popen(
            list(args),
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=errors,
            creationflags=WINDOWLESS,
        )
        assert process.stdin and process.stdout
        try:
            process.stdin.write(stdin_text.encode("utf-8"))
            process.stdin.close()
        except BrokenPipeError:
            pass
        events: list[Event] = []
        try:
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
        errors.seek(0)
        return events, process.returncode, errors.read()
