import base64
import json
import shlex
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest import mock

from reader_testing import replies
from reader_testing.backends import claude_cli, cli
from reader_testing.endpoints import Entry

LOCAL = cast(Entry, {"protocol": "claude-cli", "model": "claude-opus-5-5"})
REMOTE = cast(
    Entry, {"protocol": "claude-cli", "ssh": "devbox", "model": "claude-opus-5-5"}
)


def init_event(session_id: str = "s1", version: str = "2.1.328") -> dict[str, Any]:
    return {
        "type": "system",
        "subtype": "init",
        "session_id": session_id,
        "claude_code_version": version,
    }


def assistant_event(
    content: list[dict[str, Any]],
    *,
    error: str | None = None,
    stop_details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "type": "assistant",
        "message": {
            "role": "assistant",
            "content": content,
            "stop_details": stop_details,
        },
    }
    if error is not None:
        event["error"] = error
    return event


def result_event(**extra: Any) -> dict[str, Any]:
    return {
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "stop_reason": "end_turn",
        "session_id": "s1",
        "result": "答",
        "usage": {"input_tokens": 2, "output_tokens": 4},
        **extra,
    }


class Process:
    """A stand-in for subprocess.Popen that records invocation details and emits scripted NDJSON events."""

    def __init__(
        self,
        events: list[dict[str, Any]],
        returncode: int = 0,
        stderr: str = "",
    ) -> None:
        self.events = events
        self.returncode = returncode
        self.stderr_text = stderr
        self.started: dict[str, Any] = {}
        self.written = ""
        self.killed = False

    def __call__(
        self, args: list[str], cwd: Path | None = None, stderr: Any = None, **_: Any
    ) -> Process:
        prompt_text: str | None = None
        if "--system-prompt-file" in args:
            prompt_text = Path(args[args.index("--system-prompt-file") + 1]).read_text()
        self.started = {"args": args, "cwd": cwd, "prompt_text": prompt_text}
        if stderr is not None and self.stderr_text:
            stderr.write(self.stderr_text)
        self.stdin = mock.Mock()
        self.stdin.write.side_effect = self._capture
        self.stdout = iter(
            (json.dumps(e, ensure_ascii=False) + "\n").encode("utf-8")
            for e in self.events
        )
        return self

    def _capture(self, data: bytes) -> int:
        self.written += data.decode("utf-8")
        return len(data)

    def __enter__(self) -> Process:
        return self

    def __exit__(self, *_: Any) -> None:
        pass

    def kill(self) -> None:
        self.killed = True

    def wait(self) -> int:
        return self.returncode


def run_remote(
    events: list[dict[str, Any]],
    request: claude_cli.Request,
    *,
    effort: str | None = "xhigh",
    entry: Entry = REMOTE,
    returncode: int = 0,
    stderr: str = "",
    on_start: Any = None,
) -> tuple[replies.Reply, Process]:
    process = Process(events, returncode=returncode, stderr=stderr)
    with (
        mock.patch.object(cli.subprocess, "Popen", process),
        mock.patch.object(claude_cli.shutil, "which", return_value="ssh"),
    ):
        return claude_cli.run(entry, request, effort, on_start), process


def run_local(
    events: list[dict[str, Any]],
    request: claude_cli.Request,
    cache: Path,
    *,
    effort: str | None = "high",
    returncode: int = 0,
    stderr: str = "",
) -> tuple[replies.Reply, Process]:
    process = Process(events, returncode=returncode, stderr=stderr)
    with (
        mock.patch.object(cli.subprocess, "Popen", process),
        mock.patch.object(claude_cli.shutil, "which", return_value="claude"),
        mock.patch.dict(
            claude_cli.os.environ,
            {"LOCALAPPDATA": str(cache), "XDG_CACHE_HOME": str(cache)},
        ),
    ):
        return claude_cli.run(LOCAL, request, effort), process


class RunTest(unittest.TestCase):
    def test_remote_ssh_bootstrap_sends_args_system_prompt_and_message_on_stdin(
        self,
    ) -> None:
        started: list[str] = []
        request = claude_cli.Request(
            None,
            "你是读者。\n包含'单引号'与$变量。",
            [{"type": "text", "text": "问"}],
            search=True,
        )
        reply, process = run_remote(
            [
                init_event("s1"),
                assistant_event(
                    [
                        {"type": "thinking", "thinking": "先想一步"},
                        {"type": "tool_use", "name": "WebSearch", "input": {}},
                        {"type": "text", "text": "答"},
                    ]
                ),
                result_event(session_id="s1"),
            ],
            request,
            on_start=started.append,
        )
        ssh_args = process.started["args"]
        self.assertEqual(ssh_args[0], "ssh")
        self.assertIn("BatchMode=yes", ssh_args)
        self.assertIn("devbox", ssh_args)
        self.assertNotIn("'", claude_cli.REMOTE_BOOTSTRAP)
        self.assertNotIn("\\", claude_cli.REMOTE_BOOTSTRAP)

        args_b64, sys_b64, msg_json = process.written.splitlines()
        remote_argv = shlex.split(base64.b64decode(args_b64).decode("utf-8"))
        self.assertEqual(remote_argv[0], "claude")
        self.assertIn("--safe-mode", remote_argv)
        self.assertIn("--disable-slash-commands", remote_argv)
        self.assertIn("--strict-mcp-config", remote_argv)
        self.assertEqual(
            remote_argv[remote_argv.index("--tools") + 1], "WebSearch,WebFetch"
        )
        self.assertEqual(
            remote_argv[remote_argv.index("--allowedTools") + 1], "WebSearch,WebFetch"
        )
        self.assertEqual(base64.b64decode(sys_b64).decode("utf-8"), request.instruction)
        self.assertEqual(
            json.loads(msg_json)["message"]["content"], [{"type": "text", "text": "问"}]
        )
        self.assertEqual(
            (reply.text, reply.thinking, reply.searches, reply.raw, started),
            (
                "答",
                "先想一步",
                1,
                ({"session_id": "s1", "version": "2.1.328"},),
                ["claude session s1"],
            ),
        )

    def test_resumed_turn_forks_session_with_empty_system_prompt_line(self) -> None:
        request = claude_cli.Request(
            "s0", "", [{"type": "text", "text": "追问"}], search=False
        )
        reply, process = run_remote(
            [init_event("s2"), result_event(session_id="s2", result="续答")],
            request,
        )
        args_b64, sys_b64, _ = process.written.splitlines()
        remote_argv = shlex.split(base64.b64decode(args_b64).decode("utf-8"))
        self.assertEqual(remote_argv[remote_argv.index("--resume") + 1], "s0")
        self.assertIn("--fork-session", remote_argv)
        self.assertIn("--session-id", remote_argv)
        self.assertEqual(remote_argv[remote_argv.index("--tools") + 1], "")
        self.assertNotIn("--allowedTools", remote_argv)
        self.assertEqual(sys_b64, "")
        self.assertEqual(reply.raw, ({"session_id": "s2", "version": "2.1.328"},))

    def test_local_run_writes_system_prompt_file_and_reads_structured_output(
        self,
    ) -> None:
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
        }
        request = claude_cli.Request(
            None, "规则", [{"type": "text", "text": "问"}], search=False, schema=schema
        )
        with tempfile.TemporaryDirectory() as d:
            reply, process = run_local(
                [
                    init_event("s1"),
                    result_event(
                        stop_reason="tool_use",
                        result='{"ok":true}',
                        structured_output={"ok": True},
                    ),
                ],
                request,
                Path(d),
            )
            self.assertEqual(process.started["prompt_text"], "规则")
            self.assertEqual(reply.text, '{"ok": true}')
            with self.assertRaisesRegex(RuntimeError, "结构化"):
                run_local(
                    [init_event("s1"), result_event(result="纯文本")], request, Path(d)
                )

    def test_error_classification_covers_gone_refusal_truncated_retryable_and_permanent(
        self,
    ) -> None:
        resumed = claude_cli.Request(
            "s0", "", [{"type": "text", "text": "问"}], search=False
        )
        fresh = claude_cli.Request(
            None, "", [{"type": "text", "text": "问"}], search=False
        )
        with self.assertRaises(replies.Gone):
            run_remote(
                [
                    result_event(
                        is_error=True,
                        subtype="error_during_execution",
                        errors=["No conversation found with session ID: s0"],
                    )
                ],
                resumed,
            )
        reply, _ = run_remote(
            [
                init_event("s1"),
                assistant_event([], stop_details={"category": "cyber"}),
                result_event(stop_reason="refusal", result=""),
            ],
            claude_cli.Request(
                None,
                "",
                [{"type": "text", "text": "问"}],
                search=False,
                schema={"type": "object"},
            ),
        )
        self.assertEqual((reply.refusal, reply.text), ("cyber", ""))

        with self.assertRaises(replies.Truncated):
            run_remote(
                [init_event("s1"), result_event(stop_reason="max_tokens", result="")],
                fresh,
            )
        with self.assertRaises(replies.Retryable):
            run_remote(
                [
                    init_event("s1"),
                    assistant_event([], error="overloaded"),
                    result_event(
                        is_error=True, api_error_status=529, result="Overloaded"
                    ),
                ],
                fresh,
            )
        with self.assertRaisesRegex(RuntimeError, "额度重置时间") as caught:
            run_remote(
                [
                    init_event("s1"),
                    {
                        "type": "rate_limit_event",
                        "rate_limit_info": {"resetsAt": 1795291200},
                    },
                    assistant_event([], error="rate_limit"),
                    result_event(is_error=True, api_error_status=429, result="Limit"),
                ],
                fresh,
            )
        self.assertNotIsInstance(caught.exception, replies.Retryable)
        with self.assertRaisesRegex(RuntimeError, "401") as caught:
            run_remote(
                [
                    init_event("s1"),
                    assistant_event([], error="authentication_failed"),
                    result_event(
                        is_error=True,
                        api_error_status=401,
                        result="API Error: 401 OAuth expired",
                    ),
                ],
                fresh,
            )
        self.assertNotIsInstance(caught.exception, replies.Retryable)

    def test_ssh_and_bootstrap_failures_distinguish_before_and_after_init(
        self,
    ) -> None:
        fresh = claude_cli.Request(
            None, "", [{"type": "text", "text": "问"}], search=False
        )
        for code, stderr, clue in (
            (
                255,
                "user@example.invalid: Permission denied (publickey).",
                "Permission denied",
            ),
            (
                claude_cli.BOOTSTRAP_EXIT,
                "reader-testing: workdir /x is inside a git repository",
                "git repository",
            ),
            (127, "sh: claude: not found", "not found"),
        ):
            with self.assertRaisesRegex(RuntimeError, clue) as caught:
                run_remote([], fresh, returncode=code, stderr=stderr)
            self.assertNotIsInstance(caught.exception, replies.Retryable)
        # Once claude emitted init, an exit with 70 or 255 is an interrupted claude run, not a bootstrap failure.
        for code in (claude_cli.BOOTSTRAP_EXIT, 255, 1):
            with self.assertRaises(replies.Retryable):
                run_remote([init_event("s1")], fresh, returncode=code)

    def test_local_workdir_rejects_git_repo(self) -> None:
        fresh = claude_cli.Request(
            None, "", [{"type": "text", "text": "问"}], search=False
        )
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d)
            (cache / ".git").mkdir()
            with (
                mock.patch.object(claude_cli.shutil, "which", return_value="claude"),
                mock.patch.object(cli.subprocess, "Popen") as popen,
                mock.patch.dict(
                    claude_cli.os.environ,
                    {"LOCALAPPDATA": str(cache), "XDG_CACHE_HOME": str(cache)},
                ),
                self.assertRaisesRegex(RuntimeError, "git 仓库"),
            ):
                claude_cli.run(LOCAL, fresh, None)
            popen.assert_not_called()


class CliStreamTest(unittest.TestCase):
    def test_early_exit_with_large_stdin_reports_exit_code_and_stderr(self) -> None:
        events, code, stderr = cli.run_stream(
            [
                sys.executable,
                "-c",
                "import sys; sys.stderr.write('boom\\n'); sys.exit(255)",
            ],
            "x" * (2 * 1024 * 1024) + "\n",
        )
        self.assertEqual((events, code, stderr.strip()), ([], 255, "boom"))

    def test_stdout_written_before_reading_large_stdin_does_not_deadlock(self) -> None:
        script = (
            "import json, sys; "
            "print(json.dumps({'pad': 'a' * 200000}), flush=True); "
            "n = len(sys.stdin.read()); "
            "print(json.dumps({'read': n}), flush=True)"
        )
        payload = "b" * (512 * 1024) + "\n"
        events, code, stderr = cli.run_stream([sys.executable, "-c", script], payload)
        self.assertEqual(
            (code, stderr, len(events), events[-1]["read"]), (0, "", 2, len(payload))
        )


if __name__ == "__main__":
    unittest.main()
