"""Subprocess execution and workspace checks shared by CLI-hosted model backends."""

import errno
import json
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import IO

from replies import Event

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
