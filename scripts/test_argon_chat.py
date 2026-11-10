import contextlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest import mock

import argon_chat
import models
from argon_chat import Message
from endpoints import Entry, WireProtocol


def entry(protocol: WireProtocol) -> Entry:
    return cast(Entry, {"protocol": protocol, "base_url": "http://x", "model": "m", "api_key": "k"})


GEMINI = entry("gemini-interactions")
Q1: Message = {"role": "user", "text": "q1"}
A1: Message = {"role": "assistant", "text": "a1"}
Q2: Message = {"role": "user", "text": "q2"}


class SnapshotTest(unittest.TestCase):
    def test_a_sent_image_keeps_its_bytes_after_the_original_is_rewritten(self) -> None:
        # A poster re-rendered under the same name after it was sent must not change the earlier turn.
        with tempfile.TemporaryDirectory() as d:
            src, store = Path(d) / "poster.png", Path(d) / "argon_images"
            src.write_bytes(b"version 1")
            first = argon_chat.snapshot(src, store)
            src.write_bytes(b"version 2")
            second = argon_chat.snapshot(src, store)
            self.assertEqual(Path(first).read_bytes(), b"version 1")
            self.assertNotEqual(first, second)
            self.assertEqual(argon_chat.snapshot(src, store), second)


class InteractionsTest(unittest.TestCase):
    def test_first_turn_sends_the_message_and_offers_search(self) -> None:
        body = argon_chat.interactions_body(GEMINI, [{"role": "user", "text": "q"}], "high", True)
        self.assertEqual(body["input"], [{"type": "text", "text": "q"}])
        self.assertEqual(body["tools"], [{"type": "google_search"}])
        self.assertTrue(body["store"])
        self.assertNotIn("previous_interaction_id", body)

    def test_later_turn_sends_only_the_new_message_after_the_last_interaction(self) -> None:
        body = argon_chat.interactions_body(GEMINI, [Q1, {"role": "assistant", "text": "a1", "interaction_id": "v1_a"}, Q2], "high", False)
        self.assertEqual(body["input"], [{"type": "text", "text": "q2"}])
        self.assertEqual(body["previous_interaction_id"], "v1_a")
        self.assertNotIn("tools", body)

    def test_a_conversation_without_a_stored_interaction_is_sent_whole(self) -> None:
        # conv files written before replies carried an interaction id would otherwise lose their history.
        body = argon_chat.interactions_body(GEMINI, [Q1, A1, Q2], "high", False)
        self.assertEqual(body["input"], [{"type": "user_input", "content": [{"type": "text", "text": "q1"}]},
                                         {"type": "model_output", "content": [{"type": "text", "text": "a1"}]},
                                         {"type": "user_input", "content": [{"type": "text", "text": "q2"}]}])
        self.assertNotIn("previous_interaction_id", body)

    def test_other_protocols_resend_the_whole_history(self) -> None:
        body = argon_chat.history_body(entry("openai-responses"), [Q1, A1, Q2], "high")
        self.assertEqual([m["role"] for m in body["input"]], ["user", "assistant", "user"])
        self.assertEqual(body["input"][1]["content"][0]["type"], "output_text")

    def test_no_effort_leaves_the_thinking_settings_to_the_model(self) -> None:
        self.assertNotIn("generation_config", argon_chat.interactions_body(GEMINI, [Q1], None, False))
        claude = argon_chat.history_body(entry("anthropic"), [Q1], None)
        self.assertFalse({"thinking", "output_config"} & claude.keys())


class MainTest(unittest.TestCase):
    def test_the_chat_effort_applies_and_a_declined_turn_is_not_saved(self) -> None:
        with tempfile.TemporaryDirectory() as d, contextlib.chdir(d):
            Path("reader-testing.json").write_text(json.dumps({"readers": {"argon": GEMINI | {"effort": "medium", "chat_effort": "high"}}}))
            Path("m.md").write_text("问题")
            sent: list[dict[str, Any]] = []
            replies = iter([models.Reply("答", {}, interaction_id="v1"), models.Reply("", {}, refusal="reasoning_extraction")])

            def stream(entry: Entry, body: dict[str, Any]) -> models.Reply:
                sent.append(body)
                return next(replies)

            with mock.patch.object(models, "stream", stream), mock.patch.object(sys, "argv", ["argon_chat.py", "c", "m.md"]):
                argon_chat.main()
                with self.assertRaisesRegex(SystemExit, "declined"):
                    argon_chat.main()
            conv = json.loads(Path("conv_c.json").read_text())
        self.assertEqual(sent[0]["generation_config"], {"thinking_level": "high"})
        self.assertEqual(sent[1]["previous_interaction_id"], "v1")
        self.assertEqual([m["role"] for m in conv], ["user", "assistant"])


if __name__ == "__main__":
    unittest.main()
