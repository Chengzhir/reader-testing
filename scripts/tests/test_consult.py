import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest import mock

import consult
from reader_testing import conversation, dispatch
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
            src, store = Path(d) / "poster.png", Path(d) / "consult_attachments"
            src.write_bytes(b"\x89PNG version 1")
            first = consult.snapshot(src, store)
            src.write_bytes(b"\x89PNG version 2")
            second = consult.snapshot(src, store)
            self.assertEqual(
                (Path(first.path).read_bytes(), Path(first.path).name, first.mime),
                (b"\x89PNG version 1", "poster.png", "image/png"),
            )
            self.assertNotEqual(first, second)
            self.assertEqual(consult.snapshot(src, store), second)


class MessageTest(unittest.TestCase):
    def test_each_attachment_follows_its_name(self) -> None:
        image = Media("C:/a/poster.png", "image/png")
        self.assertEqual(
            consult.segments("问", [image]),
            [("问\n\n（附件：poster.png）\n", False), (image, False)],
        )

    def test_persona_files_are_joined_in_order_and_none_is_optional(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as d:
            persona, rules = Path(d, "p.md"), Path(d, "r.md")
            persona.write_text("你是编辑。\n")
            rules.write_text("规则\n")
            self.assertEqual(
                conversation.load_persona([str(persona), str(rules)], allow_none=True),
                "你是编辑。\n\n规则",
            )
            with self.assertRaisesRegex(SystemExit, "none"):
                conversation.load_persona(["none", str(persona)], allow_none=True)
        self.assertEqual(conversation.load_persona(["none"], allow_none=True), "")
        with self.assertRaisesRegex(SystemExit, "none"):
            conversation.load_persona(["none"])
        with self.assertRaisesRegex(SystemExit, "--persona"):
            conversation.load_persona([], allow_none=True)

    def test_sources_are_numbered_once_per_page_and_marked_after_each_passage(
        self,
    ) -> None:
        citations = [
            Citation(3, "https://r/1", "a"),
            Citation(6, "https://r/2", "b"),
            Citation(6, "https://r/1", "a"),
        ]
        text = consult.with_sources(
            "甲乙。丙丁。", citations, {"https://r/1": "https://a.example/"}
        )
        self.assertEqual(
            text,
            "甲乙。[1]丙丁。[1,2]\n\n来源：\n1. a https://a.example/\n2. b https://r/2\n",
        )
        self.assertEqual(consult.with_sources("无来源", [], {}), "无来源")

    def test_google_s_redirects_are_resolved_whether_cited_or_written_in_the_answer(
        self,
    ) -> None:
        cited, written = (
            f"https://vertexaisearch.cloud.google.com/grounding-api-redirect/{n}"
            for n in ("AUZ_a-1", "AUZ_b=2")
        )

        def target(entry: Entry, url: str) -> str:
            return url.replace("vertexaisearch", "x")

        with mock.patch.object(consult, "_target", target):
            targets = consult.resolve(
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


class AskTest(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(
            contextlib.chdir(self.enterContext(tempfile.TemporaryDirectory()))
        )
        Path("reader-testing.json").write_text(
            json.dumps({"endpoints": {"google": GEMINI, "claude": CLAUDE}})
        )
        Path("m.md").write_text("问题")
        Path("a.md").write_text("身份")
        Path("b.md").write_text("规则")
        self.sent: list[tuple[str, str, str | None, bool, list[Turn]]] = []

    def ask(self, *argv: str, reply: Reply | None = None) -> str:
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
            mock.patch.object(sys, "argv", ["consult.py", *argv]),
            contextlib.redirect_stdout(out),
        ):
            consult.main()
        return out.getvalue()

    def test_a_new_conversation_requires_persona_and_takes_its_persona_in_order(
        self,
    ) -> None:
        with self.assertRaisesRegex(SystemExit, "--persona"):
            self.ask("--out", "o", "c", "m.md")
        stdout = self.ask(
            "--persona",
            "a.md",
            "--persona",
            "b.md",
            "--out",
            "o",
            "c",
            "m.md",
            reply=Reply(
                "答",
                ({"input_tokens": 10, "input_tokens_details": {"cached_tokens": 4}},),
                interaction_id="i",
            ),
        )
        conv = Conversation.load(Path("o/conv_c.json"))
        self.assertEqual(
            (conv.system, conv.endpoint, conv.model),
            ("身份\n\n规则", "google", "carbon"),
        )
        self.assertEqual(
            self.sent[0][:4], ("gemini-interactions", "carbon", "medium", True)
        )
        self.assertEqual(Path("o/reply_c_1.md").read_text(), "答")
        self.assertIn(
            "usage: calls=1 input_tokens=10 input_tokens_details.cached_tokens=4",
            stdout,
        )

    def test_a_later_turn_goes_on_with_the_conversation_s_endpoint_and_rejects_persona(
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
        with self.assertRaisesRegex(SystemExit, "--persona"):
            self.ask("--persona", "b.md", "r", "m.md")
        self.ask("--effort", "high", "--no-search", "r", "m.md")
        protocol, model, effort, search, turns = self.sent[0]
        self.assertEqual(
            (protocol, model, effort, search), ("anthropic", "m", "high", False)
        )
        self.assertEqual(turns[-1]["text"], "问题")
        self.assertEqual(Conversation.load(Path("conv_r.json")).system, "你是读者。")

    def test_a_model_chosen_for_a_turn_is_recorded_and_a_refused_turn_is_not_saved(
        self,
    ) -> None:
        self.ask("--persona", "none", "--model", "argon", "c", "m.md")
        conv = Conversation.load(Path("conv_c.json"))
        self.assertEqual((conv.system, conv.model), ("", "argon"))
        with self.assertRaisesRegex(SystemExit, "安全分类器"):
            self.ask(
                "c", "m.md", reply=Reply("", ({},), refusal="reasoning_extraction")
            )
        self.assertEqual(len(Conversation.load(Path("conv_c.json")).turns), 2)

    def test_an_attachment_goes_from_its_copy_and_the_reply_lists_its_sources(
        self,
    ) -> None:
        Path("t.md").write_text("待审正文")
        self.ask(
            "--persona",
            "b.md",
            "c",
            "m.md",
            "t.md",
            reply=Reply(
                "答。", ({},), citations=(Citation(2, "https://a.example/", "a"),)
            ),
        )
        segments = self.sent[0][4][-1].get("segments") or []
        self.assertEqual(segments[0]["text"], "问题\n\n（附件：t.md）\n")
        self.assertTrue(
            Path(segments[1]["file"]).is_relative_to(
                Path("consult_attachments").resolve()
            )
        )
        self.assertEqual(
            Path("reply_c_1.md").read_text(),
            "答。[1]\n\n来源：\n1. a https://a.example/\n",
        )
        self.assertEqual(
            Conversation.load(Path("conv_c.json")).turns[-1]["text"], "答。"
        )


if __name__ == "__main__":
    unittest.main()
