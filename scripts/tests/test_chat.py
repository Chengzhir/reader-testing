import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest import mock

import cli
from reader_testing import chat, conversation, dispatch
from reader_testing.conversation import Conversation, Media, Turn
from reader_testing.endpoints import Entry
from reader_testing.replies import Citation, Reply

GEMINI = {
    "protocol": "gemini-interactions",
    "base_url": "https://generativelanguage.googleapis.com/v1beta",
    "model": "carbon",
    "api_key": "k",
    "effort": "medium",
}
CLAUDE = {
    "protocol": "anthropic",
    "base_url": "http://x/v1",
    "model": "m",
    "api_key": "k",
}


class SnapshotTest(unittest.TestCase):
    def test_a_sent_file_keeps_its_name_and_its_bytes_after_the_original_is_rewritten(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as d:
            src, store = Path(d) / "poster.png", Path(d) / "attachments"
            src.write_bytes(b"\x89PNG version 1")
            first = chat.snapshot(src, store)
            src.write_bytes(b"\x89PNG version 2")
            second = chat.snapshot(src, store)
            self.assertEqual(
                (Path(first.path).read_bytes(), Path(first.path).name, first.mime),
                (b"\x89PNG version 1", "poster.png", "image/png"),
            )
            self.assertNotEqual(first, second)
            self.assertEqual(chat.snapshot(src, store), second)


class MessageTest(unittest.TestCase):
    def test_rules_and_attachments_use_distinct_labels_in_order(self) -> None:
        image = Media("C:/a/poster.png", "image/png")
        self.assertEqual(
            chat.segments("问", [("rules/style.md", "规则正文")], [image]),
            [
                (
                    "问\n\n（以下规则自本轮起生效：rules/style.md）\n规则正文\n\n（附件：poster.png）\n",
                    False,
                ),
                (image, False),
            ],
        )

    def test_persona_and_join_files(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            persona, rules = Path(d, "p.md"), Path(d, "r.md")
            persona.write_text("你是编辑。\n")
            rules.write_text("规则\n")
            self.assertEqual(
                cli.load_persona([str(persona), str(rules)]),
                "你是编辑。\n\n规则",
            )
            with self.assertRaisesRegex(SystemExit, "none"):
                cli.load_persona(["none", str(persona)])
        self.assertEqual(cli.load_persona(["none"]), "")
        self.assertEqual(conversation.join_files([]), "")

    def test_sources_are_numbered_once_per_page_and_marked_after_each_passage(
        self,
    ) -> None:
        citations = [
            Citation(3, "https://r/1", "a"),
            Citation(6, "https://r/2", "b"),
            Citation(6, "https://r/1", "a"),
        ]
        text = chat.with_sources(
            "甲乙。丙丁。", citations, {"https://r/1": "https://a.example/"}
        )
        self.assertEqual(
            text,
            "甲乙。[1]丙丁。[1,2]\n\n来源：\n1. a https://a.example/\n2. b https://r/2\n",
        )
        self.assertEqual(chat.with_sources("无来源", [], {}), "无来源")

    def test_google_s_redirects_are_resolved_whether_cited_or_written_in_the_answer(
        self,
    ) -> None:
        cited, written = (
            f"https://vertexaisearch.cloud.google.com/grounding-api-redirect/{n}"
            for n in ("AUZ_a-1", "AUZ_b=2")
        )

        def target(entry: Entry, url: str) -> str:
            return url.replace("vertexaisearch", "x")

        with mock.patch.object(chat, "_target", target):
            targets = chat.resolve_redirects(
                cast(Entry, {}),
                [Citation(1, cited, "a"), Citation(2, "https://y/", "b")],
                f"见 [b]({written})。",
            )
        self.assertEqual(
            targets,
            {
                cited: target(cast(Entry, {}), cited),
                written: target(cast(Entry, {}), written),
            },
        )


class ChatCliTest(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(
            contextlib.chdir(self.enterContext(tempfile.TemporaryDirectory()))
        )
        Path("reader-testing.json").write_text(
            json.dumps({"endpoints": {"google": GEMINI, "claude": CLAUDE}})
        )
        Path("m.md").write_text("问题")
        Path("p.md").write_text("你是读者。")
        Path("r.md").write_text("规则内容")
        self.sent: list[tuple[str, str, str | None, bool, list[Turn]]] = []

    def invoke(self, *argv: str, reply: Reply | None = None) -> str:
        def send(
            entry: Entry,
            conv: Conversation,
            effort: str | None,
            search: bool = False,
            **_: Any,
        ) -> Reply:
            self.sent.append(
                (entry["protocol"], entry["model"], effort, search, list(conv.turns))
            )
            return reply or Reply("答", ({},), interaction_id="i")

        out = io.StringIO()
        with (
            mock.patch.object(dispatch, "send", send),
            mock.patch.object(sys, "argv", ["cli.py", *argv]),
            contextlib.redirect_stdout(out),
        ):
            cli.main()
        return out.getvalue()

    def test_new_session_requires_persona_and_rejects_existing_file(
        self,
    ) -> None:
        # Missing session without --persona must fail rather than silently creating a fresh session.
        with self.assertRaisesRegex(SystemExit, "不存在"):
            self.invoke("chat", "--rule", "r.md", "o/s.json", "m.md")
        with self.assertRaisesRegex(SystemExit, "none"):
            self.invoke(
                "chat", "--persona", "none", "--persona", "p.md", "o/s.json", "m.md"
            )

        stdout = self.invoke(
            "chat",
            "--persona",
            "p.md",
            "--rule",
            "r.md",
            "o/s.json",
            "m.md",
            reply=Reply(
                "答",
                ({"input_tokens": 10, "input_tokens_details": {"cached_tokens": 4}},),
                interaction_id="i",
            ),
        )
        conv = Conversation.load(Path("o/s.json"))
        self.assertEqual(
            (conv.system, conv.endpoint, conv.model),
            ("你是读者。", "google", "carbon"),
        )
        self.assertIn(
            "（以下规则自本轮起生效：r.md）\n规则内容", self.sent[0][4][-1]["text"]
        )
        # Search defaults to False unless --search is passed.
        self.assertEqual(
            self.sent[0][:4], ("gemini-interactions", "carbon", "medium", False)
        )
        self.assertEqual(Path("o/s.reply.1.md").read_text(), "答")
        self.assertIn(
            "usage: calls=1 input_tokens=10 input_tokens_details.cached_tokens=4",
            stdout,
        )

        # Trying to create again on an existing file must fail rather than silently continuing.
        with self.assertRaisesRegex(SystemExit, "已存在"):
            self.invoke(
                "chat", "--persona", "none", "--rule", "r.md", "o/s.json", "m.md"
            )

    def test_continuing_session_keeps_endpoint_attaches_rules_to_turn_and_numbers_replies_by_turn(
        self,
    ) -> None:
        Conversation(
            "你是读者。",
            [
                conversation.user_turn([("读", False)]),
                {"role": "assistant", "text": "好"},
            ],
            "claude",
            "m",
        ).save(Path("conv_r.json"))
        self.invoke(
            "chat",
            "--effort",
            "high",
            "--search",
            "--rule",
            "r.md",
            "conv_r.json",
            "m.md",
        )
        protocol, model, effort, search, turns = self.sent[0]
        self.assertEqual(
            (protocol, model, effort, search), ("anthropic", "m", "high", True)
        )
        self.assertIn("（以下规则自本轮起生效：r.md）\n规则内容", turns[-1]["text"])
        updated = Conversation.load(Path("conv_r.json"))
        self.assertEqual((updated.system, updated.effort), ("你是读者。", "high"))
        self.assertTrue(Path("conv_r.reply.2.md").is_file())

        # Subsequent turns on the same endpoint inherit the persisted effort, and --effort default persists None.
        self.invoke("chat", "conv_r.json", "m.md")
        self.assertEqual(self.sent[1][:3], ("anthropic", "m", "high"))
        self.invoke("chat", "--effort", "default", "conv_r.json", "m.md")
        self.assertEqual(self.sent[2][:3], ("anthropic", "m", None))
        self.invoke("chat", "conv_r.json", "m.md")
        self.assertEqual(self.sent[3][:3], ("anthropic", "m", None))

        # Switching endpoints resets model and effort to the new endpoint's defaults.
        self.invoke("chat", "--endpoint", "google", "conv_r.json", "m.md")
        self.assertEqual(self.sent[4][:3], ("gemini-interactions", "carbon", "medium"))

    def test_persona_none_allows_bare_or_rule_only_sessions_and_refusal_leaves_session_unchanged(
        self,
    ) -> None:
        self.invoke("chat", "--persona", "none", "--model", "argon", "c.json", "m.md")
        conv = Conversation.load(Path("c.json"))
        self.assertEqual((conv.system, conv.model), ("", "argon"))
        with self.assertRaisesRegex(SystemExit, "安全分类器"):
            self.invoke(
                "chat",
                "c.json",
                "m.md",
                reply=Reply("", ({},), refusal="reasoning_extraction"),
            )
        self.assertEqual(len(Conversation.load(Path("c.json")).turns), 2)

    def test_an_attachment_goes_from_its_copy_and_the_reply_lists_its_sources(
        self,
    ) -> None:
        Path("t.md").write_text("待审正文")
        self.invoke(
            "chat",
            "--persona",
            "none",
            "--rule",
            "r.md",
            "c.json",
            "m.md",
            "t.md",
            reply=Reply(
                "答。", ({},), citations=(Citation(2, "https://a.example/", "a"),)
            ),
        )
        self.assertEqual(Conversation.load(Path("c.json")).system, "")
        segments = self.sent[0][4][-1].get("segments") or []
        self.assertEqual(
            segments[0]["text"],
            "问题\n\n（以下规则自本轮起生效：r.md）\n规则内容\n\n（附件：t.md）\n",
        )
        self.assertTrue(
            Path(segments[1]["file"]).is_relative_to(Path("attachments").resolve())
        )
        self.assertEqual(
            Path("c.reply.1.md").read_text(),
            "答。[1]\n\n来源：\n1. a https://a.example/\n",
        )
        self.assertEqual(Conversation.load(Path("c.json")).turns[-1]["text"], "答。")


class CheckCliTest(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(
            contextlib.chdir(self.enterContext(tempfile.TemporaryDirectory()))
        )
        Path("missing.key").unlink(missing_ok=True)
        Path("present.key").write_text("secret-key\n")
        Path("reader-testing.json").write_text(
            json.dumps(
                {
                    "endpoints": {
                        "ok_api": {
                            "protocol": "anthropic",
                            "base_url": "http://x/v1",
                            "model": "m1",
                            "api_key_file": "present.key",
                        },
                        "missing_api": {
                            "protocol": "openai-responses",
                            "base_url": "http://y/v1",
                            "model": "m2",
                            "api_key_file": "missing.key",
                        },
                        "remote_cli": {
                            "protocol": "claude-cli",
                            "ssh": "devbox",
                            "program": "/opt/claude",
                            "model": "m3",
                        },
                    }
                }
            )
        )

    def run_check(self, *argv: str, reply: Reply | None = None) -> str:
        out = io.StringIO()
        with (
            mock.patch.object(
                dispatch,
                "send",
                return_value=reply or Reply("OK", ({"output_tokens": 1},)),
            ),
            mock.patch.object(sys, "argv", ["cli.py", "check", *argv]),
            contextlib.redirect_stdout(out),
        ):
            cli.main()
        return out.getvalue()

    def test_static_check_reports_each_endpoint_without_failing_on_unused_missing_key(
        self,
    ) -> None:
        with mock.patch("shutil.which", return_value="/usr/bin/ssh"):
            out = self.run_check()
        self.assertIn("[OK] ok_api [default]", out)
        self.assertIn("密钥文件存在", out)
        self.assertIn("[WARN] missing_api", out)
        self.assertIn("密钥文件缺失", out)
        self.assertIn("[OK] remote_cli", out)
        self.assertIn("远端命令未检查", out)

    def test_static_check_rejects_model_or_effort_without_endpoint(self) -> None:
        with self.assertRaisesRegex(SystemExit, "未指定 --endpoint"):
            self.run_check("--model", "m1")
        with self.assertRaisesRegex(SystemExit, "未指定 --endpoint"):
            self.run_check("--effort", "high")

    def test_live_check_probes_selected_endpoint_and_reports_usage(self) -> None:
        out = self.run_check("--endpoint", "ok_api")
        self.assertIn("[OK] ok_api", out)
        self.assertIn("reply='OK'", out)
        self.assertIn("calls=1", out)
        with self.assertRaisesRegex(SystemExit, "拒答"):
            self.run_check(
                "--endpoint",
                "ok_api",
                reply=Reply("", ({},), refusal="cyber"),
            )


if __name__ == "__main__":
    unittest.main()
