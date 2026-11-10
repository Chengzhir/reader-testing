import tempfile
import unittest
from pathlib import Path

import argon_chat


class SnapshotTest(unittest.TestCase):
    def test_a_sent_image_keeps_its_bytes_after_the_original_is_rewritten(self):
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


GEMINI = {"protocol": "gemini-interactions", "model": "m"}


class InteractionsTest(unittest.TestCase):
    def test_first_turn_sends_the_message_and_offers_search(self):
        body = argon_chat.interactions_body(GEMINI, [{"role": "user", "text": "q"}], "high", True)
        self.assertEqual(body["input"], [{"type": "text", "text": "q"}])
        self.assertEqual(body["tools"], [{"type": "google_search"}])
        self.assertTrue(body["store"])
        self.assertNotIn("previous_interaction_id", body)

    def test_later_turn_sends_only_the_new_message_after_the_last_interaction(self):
        conv = [{"role": "user", "text": "q1"}, {"role": "assistant", "text": "a1", "interaction_id": "v1_a"},
                {"role": "user", "text": "q2"}]
        body = argon_chat.interactions_body(GEMINI, conv, "high", False)
        self.assertEqual(body["input"], [{"type": "text", "text": "q2"}])
        self.assertEqual(body["previous_interaction_id"], "v1_a")
        self.assertNotIn("tools", body)

    def test_a_conversation_without_a_stored_interaction_is_sent_whole(self):
        # conv files written before replies carried an interaction id would otherwise lose their history.
        conv = [{"role": "user", "text": "q1"}, {"role": "assistant", "text": "a1"}, {"role": "user", "text": "q2"}]
        body = argon_chat.interactions_body(GEMINI, conv, "high", False)
        self.assertEqual(body["input"], [{"type": "user_input", "content": [{"type": "text", "text": "q1"}]},
                                         {"type": "model_output", "content": [{"type": "text", "text": "a1"}]},
                                         {"type": "user_input", "content": [{"type": "text", "text": "q2"}]}])
        self.assertNotIn("previous_interaction_id", body)

    def test_other_protocols_resend_the_whole_history(self):
        conv = [{"role": "user", "text": "q1"}, {"role": "assistant", "text": "a1"}, {"role": "user", "text": "q2"}]
        body = argon_chat.history_body({"protocol": "openai-responses", "model": "m"}, conv, "high")
        self.assertEqual([m["role"] for m in body["input"]], ["user", "assistant", "user"])
        self.assertEqual(body["input"][1]["content"][0]["type"], "output_text")


if __name__ == "__main__":
    unittest.main()
