import json
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest import mock

from reader_testing import replies
from reader_testing.backends import agy, cli
from reader_testing.endpoints import Entry

ENTRY = cast(Entry, {"protocol": "antigravity-cli", "model": "gemini-4-neon"})


def done(step_type: str, **extra: Any) -> dict[str, Any]:
    return {
        "event": "step_update",
        "step_update": {"state": "DONE", "step_type": step_type, **extra},
    }


def result(**extra: Any) -> dict[str, Any]:
    return {
        "event": "result",
        "result": {
            "conversation_id": "c1",
            "status": "SUCCESS",
            "response": "答\n",
            "usage": {"output_tokens": 3},
            **extra,
        },
    }


class Process:
    """A stand-in for the agy process: it keeps what it was started with and prints the scripted events."""

    def __init__(self, events: list[dict[str, Any]]) -> None:
        self.events = events
        self.started: dict[str, Any] = {}
        self.killed = False

    def __call__(self, args: list[str], cwd: Path, **_: Any) -> Process:
        workspace = Path(cwd)
        agent = workspace / ".agents" / "agents" / f"{agy.AGENT}.md"
        self.started = {
            "args": args,
            "workspace": workspace,
            "agent": agent.read_text() if agent.exists() else None,
            "files": sorted(
                str(p.relative_to(workspace))
                for p in workspace.rglob("*")
                if p.is_file() and "files" in p.parts
            ),
        }
        self.stdin = mock.Mock()
        self.stdout = iter(
            (json.dumps(e, ensure_ascii=False) + "\n").encode("utf-8")
            for e in self.events
        )
        self.returncode = 0
        return self

    def __enter__(self) -> Process:
        return self

    def __exit__(self, *_: Any) -> None:
        pass

    def kill(self) -> None:
        self.killed = True

    def wait(self) -> int:
        return 0

    def message(self) -> str:
        raw: bytes = self.stdin.write.call_args.args[0]
        return json.loads(raw.decode("utf-8"))["message"]["content"]


def run(
    events: list[dict[str, Any]], request: agy.Request, on_start: Any = None
) -> tuple[replies.Reply, Process]:
    process = Process(events)
    with (
        mock.patch.object(cli.subprocess, "Popen", process),
        mock.patch.object(agy.shutil, "which", return_value="agy"),
    ):
        return agy.run(ENTRY, request, "high", on_start), process


class RunTest(unittest.TestCase):
    def test_a_new_conversation_gets_its_instruction_and_tools_from_an_agent_file_and_files_by_path(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as d:
            image = Path(d, "图.png")
            image.write_bytes(b"\x89PNG")
            started: list[str] = []
            request = agy.Request(
                None, "你是读者。", agy.tools(True), ["看", image, "。"]
            )
            reply, process = run(
                [
                    {"event": "init", "conversation_id": "c1"},
                    done("tool", tool_name="search_web"),
                    result(),
                ],
                request,
                started.append,
            )
        args, workspace, agent = (
            process.started["args"],
            process.started["workspace"],
            process.started["agent"],
        )
        self.assertEqual(
            (args[args.index("--agent") + 1], args[args.index("--effort") + 1]),
            (agy.AGENT, "high"),
        )
        self.assertIn("--disable-slash-commands", args)
        frontmatter, body = agent.removeprefix("---\n").split("\n---\n", 1)
        self.assertIn("inheritCustomizations: false", frontmatter)
        self.assertIn("excludeDefaultComponents: true", frontmatter)
        self.assertIn("  - view_file", frontmatter)
        self.assertIn("  - search_web", frontmatter)
        self.assertIn("  - finish", frontmatter)
        self.assertEqual(body.strip(), "你是读者。")
        self.assertEqual(len(process.started["files"]), 1)
        staged = workspace / process.started["files"][0]
        self.assertEqual(staged.name, "图.png")
        self.assertIn(str(staged), process.message())
        self.assertEqual(
            (reply.text, reply.searches, reply.raw, started),
            (
                "答",
                1,
                (
                    {
                        "conversation_id": "c1",
                        "tools": ["view_file", "search_web", "finish"],
                    },
                ),
                ["agy conversation c1"],
            ),
        )

    def test_a_continued_conversation_adds_the_run_s_directory_and_a_gone_one_stops_before_the_answer(
        self,
    ) -> None:
        request = agy.Request("c0", "", agy.tools(False), ["问"])
        _, process = run(
            [{"event": "init", "conversation_id": "c0"}, result(conversation_id="c0")],
            request,
        )
        args = process.started["args"]
        self.assertEqual(
            (args[args.index("--conversation") + 1], args[args.index("--add-dir") + 1]),
            ("c0", str(process.started["workspace"])),
        )
        self.assertIsNone(process.started["agent"])
        process = Process([{"event": "init", "conversation_id": "c9"}, result()])
        with (
            mock.patch.object(cli.subprocess, "Popen", process),
            mock.patch.object(agy.shutil, "which", return_value="agy"),
            self.assertRaises(replies.Gone),
        ):
            agy.run(ENTRY, request, None)
        self.assertTrue(process.killed)

    def test_an_answer_in_a_schema_is_the_object_given_to_finish_in_this_turn(
        self,
    ) -> None:
        schema: dict[str, Any] = {"type": "object"}
        request = agy.Request(None, "", agy.tools(False), ["问"], schema)
        reply, process = run(
            [done("finish"), result(structured_output={"甲": 1})], request
        )
        self.assertEqual(
            (reply.text, request.tools), ('{"甲": 1}', ("view_file", "finish"))
        )
        self.assertIn(json.dumps(schema), process.started["args"])
        self.assertIn("finish", process.message())
        # Without finish in this turn, the structured output in the result is an earlier turn's.
        with self.assertRaisesRegex(RuntimeError, "finish"):
            run([result(structured_output={"甲": 1})], request)

    def test_a_turn_without_a_schema_that_the_model_ends_with_finish_leaves_out_the_finish_argument(
        self,
    ) -> None:
        def text(index: int, piece: str, state: str = "DONE") -> dict[str, Any]:
            return {
                "event": "step_update",
                "step_update": {
                    "state": state,
                    "step_type": "agent_response",
                    "step_index": index,
                    "text_delta": piece,
                },
            }

        events = [
            text(1, ""),
            done("tool", tool_name="search_web", step_index=2),
            text(3, "{}\n"),
            done("finish", step_index=4),
            text(5, "答案是", "ACTIVE"),
            text(5, "三。\n"),
            result(response="{}\n答案是三。\n", structured_output={}),
        ]
        reply, _ = run(events, agy.Request("c1", "", agy.tools(True), ["问"]))
        self.assertEqual(reply.text, "答案是三。")

    def test_a_failed_run_is_made_again_unless_it_failed_before_the_turn_for_a_cause_other_than_the_account_check(
        self,
    ) -> None:
        new, continued = agy.Request(None, "", (), ["问"]), agy.Request(
            "c1", "", (), ["问"]
        )
        with self.assertRaisesRegex(RuntimeError, "invalid model") as caught:
            run([result(status="ERROR", error="invalid model selection")], new)
        self.assertNotIsInstance(caught.exception, replies.Retryable)
        with self.assertRaises(replies.Retryable):
            run(
                [
                    result(
                        status="ERROR",
                        error='Eligibility check failed: Get "https://www.googleapis.com/oauth2/v2/userinfo": EOF',
                    )
                ],
                continued,
            )
        interrupted = [
            done("user_input"),
            result(status="ERROR", error="The stream was interrupted."),
        ]
        for request in (new, continued):
            with self.assertRaises(replies.Retryable):
                run([{"event": "init", "conversation_id": "c1"}, *interrupted], request)
        with self.assertRaisesRegex(RuntimeError, "未返回结果"):
            run([], agy.Request(None, "", (), ["问"]))

    def test_a_missing_agy_is_named(self) -> None:
        with (
            mock.patch.object(agy.shutil, "which", return_value=None),
            self.assertRaisesRegex(RuntimeError, "PATH"),
        ):
            agy.run(ENTRY, agy.Request(None, "", (), ["问"]), None)

    def test_a_directory_inside_a_repository_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            Path(d, ".git").mkdir()
            inner = Path(d, "a", "b")
            inner.mkdir(parents=True)
            with (
                mock.patch.object(tempfile, "tempdir", str(inner)),
                mock.patch.object(cli.subprocess, "Popen") as popen,
                self.assertRaisesRegex(RuntimeError, "git 仓库"),
            ):
                agy.run(ENTRY, agy.Request(None, "", (), ["问"]), None)
            popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
