# These tests check how models replays turns and downgrades them, which it does in private functions.
# pyright: reportPrivateUsage=false
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast
from unittest import mock

import models
import streams
from endpoints import Entry, WireProtocol
from models import Conversation, Turn
from streams import Reply

BASE = "http://x/v1"
PROTOCOLS: tuple[WireProtocol, ...] = ("openai-responses", "gemini-interactions", "anthropic")


def entry(protocol: WireProtocol, base_url: str = BASE, model: str = "m", **extra: Any) -> Entry:
    return cast(Entry, {"protocol": protocol, "base_url": base_url, "model": model, "api_key": "k", **extra})


def user(text: str, system: str = "") -> Turn:
    return models.user_turn([(text, False)], system)


def answer(protocol: WireProtocol, text: str, base_url: str = BASE, model: str = "m", **extra: Any) -> Turn:
    return cast(Turn, {"role": "assistant", "text": text, "origin": {"protocol": protocol, "base_url": base_url, "model": model}, **extra})


SIGNED = [{"type": "thinking", "thinking": "想", "signature": "SIG"}, {"type": "text", "text": "答"}]


class ReplayTest(unittest.TestCase):
    def test_claude_gets_its_endpoint_s_output_back_and_other_endpoints_thinking_as_unsigned_thinking_blocks(self) -> None:
        unsigned = [{"type": "thinking", "thinking": "旧想"}, {"type": "text", "text": "无签名"}]
        conv = Conversation("规则", [user("q1"), answer("anthropic", "答", model="m1", raw=SIGNED), user("q2"),
                                       answer("openai-responses", "外答", base_url="http://y/v1", thinking="外想"), user("q3"),
                                       answer("anthropic", "无签名", raw=unsigned, thinking="旧想"), user("q4", system="追加")])
        body = models.body(entry("anthropic", model="m2"), conv, "high", search=False)
        messages = body["messages"]
        self.assertEqual(messages[1]["content"], SIGNED)
        self.assertEqual(messages[3]["content"], [{"type": "thinking", "thinking": "外想"}, {"type": "text", "text": "外答"}])
        self.assertEqual(messages[5]["content"], unsigned)
        # An instruction added later follows its user turn, so the prefix before it stays as it was.
        self.assertEqual((messages[-2]["role"], messages[-1]), ("user", {"role": "system", "content": "追加"}))
        self.assertEqual((body["system"], body["thinking"]), ("规则", {"type": "adaptive", "display": "summarized"}))

    def test_gpt_gets_every_output_item_of_its_endpoint_back_and_one_instruction(self) -> None:
        items = [{"type": "reasoning", "id": "rs_1", "encrypted_content": "E"}, {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "答"}]}]
        conv = Conversation("规则", [user("q1"), answer("openai-responses", "答", model="old", raw=items), user("q2"),
                                       answer("anthropic", "克答", thinking="克想"), user("q3", system="追加")])
        body = models.body(entry("openai-responses"), conv, None, search=True)
        self.assertEqual(body["input"][1:3], items)
        self.assertEqual(body["input"][4]["content"], [{"type": "output_text", "text": "<thinking>\n克想\n</thinking>\n\n克答"}])
        self.assertEqual((body["instructions"], body["reasoning"]), ("规则\n\n追加", {"summary": "auto"}))

    def test_gemini_goes_on_from_its_endpoint_s_latest_interaction_with_later_turns_as_steps(self) -> None:
        conv = Conversation("规则", [user("q1"), answer("gemini-interactions", "g1", interaction_id="i1"), user("q2"),
                                       answer("anthropic", "c2", thinking="c想"), user("q3", system="追加")])
        body = models.body(entry("gemini-interactions", model="argon"), conv, "high", search=True)
        self.assertEqual(body["previous_interaction_id"], "i1")
        self.assertEqual([s["type"] for s in body["input"]], ["user_input", "thought", "model_output", "user_input"])
        self.assertEqual(body["input"][1], {"type": "thought", "summary": [{"type": "text", "text": "c想"}]})
        self.assertEqual((body["system_instruction"], body["tools"]), ("规则\n\n追加", [{"type": "google_search"}, {"type": "url_context"}]))

    def test_an_endpoint_that_can_search_is_offered_the_tool_on_every_turn_and_a_turn_may_turn_it_off(self) -> None:
        conv = Conversation("", [user("q")])
        off_choice: dict[WireProtocol, Callable[[dict[str, Any]], Any]] = {
            "anthropic": lambda b: b["tool_choice"], "openai-responses": lambda b: b["tool_choice"],
            "gemini-interactions": lambda b: b["generation_config"]["tool_choice"]}
        for protocol, choice in off_choice.items():
            on, off = (models.body(entry(protocol), conv, None, search=s) for s in (True, False))
            self.assertEqual(on["tools"], off["tools"])
            self.assertIn(choice(off), ("none", {"type": "none"}))
        self.assertNotIn("tools", models.body(entry("anthropic", search=False), conv, None, search=True))
        self.assertNotIn("thinking", models.body(entry("anthropic"), conv, None, search=False))


class AsTextTest(unittest.TestCase):
    def send(self, conv: Conversation, target: Entry, *outcomes: Reply | Exception) -> tuple[Reply, list[dict[str, Any]]]:
        bodies: list[dict[str, Any]] = []
        queue = iter(outcomes)

        def fake(entry: Entry, body: dict[str, Any], on_start: Any = None) -> Reply:
            bodies.append(body)
            outcome = next(queue)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        with mock.patch.object(streams, "stream", fake):
            return models.send(target, conv, None), bodies

    def test_claude_strips_signatures_into_unsigned_thinking_blocks_and_drops_them_if_rejected_again(self) -> None:
        conv = Conversation("", [user("q1"), answer("anthropic", "a1", raw=SIGNED, thinking="想"), user("q2"),
                                 answer("anthropic", "a2", raw=SIGNED, thinking="想"), user("q3")])
        reply, bodies = self.send(conv, entry("anthropic"), streams.Unverified("bad", 3), streams.Unverified("bad", 1),
                                  streams.Unverified("bad", 1), Reply("ok", {}))
        self.assertEqual((reply.text, len(bodies)), ("ok", 4))
        self.assertEqual(bodies[1]["messages"][1]["content"], SIGNED)
        self.assertEqual(bodies[1]["messages"][3]["content"], [{"type": "thinking", "thinking": "想"}, {"type": "text", "text": "a2"}])
        self.assertEqual(bodies[2]["messages"][1]["content"], [{"type": "thinking", "thinking": "想"}, {"type": "text", "text": "a1"}])
        self.assertEqual(bodies[3]["messages"][1]["content"], [{"type": "text", "text": "a1"}])
        self.assertEqual(bodies[3]["messages"][3]["content"], [{"type": "text", "text": "a2"}])
        self.assertEqual([(t.get("as_text"), t.get("drop_thinking")) for t in conv.turns if t["role"] == "assistant"], [(True, True), (True, True)])
        with self.assertRaises(RuntimeError):
            self.send(conv, entry("anthropic"), streams.Unverified("bad", 1))

    def test_with_an_added_instruction_every_claude_answer_goes_as_text(self) -> None:
        conv = Conversation("", [user("q1"), answer("anthropic", "a1", raw=SIGNED), user("q2", system="追加"), answer("anthropic", "a2", raw=SIGNED), user("q3")])
        self.send(conv, entry("anthropic"), streams.Unverified("bad", 3), Reply("ok", {}))
        self.assertEqual([t.get("as_text") for t in conv.turns if t["role"] == "assistant"], [True, True])

    def test_gpt_sends_only_the_answer_holding_the_named_item_as_text(self) -> None:
        def items(n: int) -> list[dict[str, Any]]:
            return [{"type": "reasoning", "id": f"rs_{n}", "encrypted_content": "E"}]
        conv = Conversation("", [user("q1"), answer("openai-responses", "a1", raw=items(1)), user("q2"), answer("openai-responses", "a2", raw=items(2)), user("q3")])
        self.send(conv, entry("openai-responses"), streams.Unverified("bad", "rs_2"), Reply("ok", {}))
        self.assertEqual([t.get("as_text") for t in conv.turns if t["role"] == "assistant"], [None, True])

    def test_gemini_rebuilds_the_conversation_once_for_a_gone_interaction_or_an_unreadable_signature(self) -> None:
        for error in (streams.Gone("404"), streams.Unverified("thought signature", None)):
            conv = Conversation("", [user("q1"), answer("gemini-interactions", "g1", interaction_id="i1"), user("q2")])
            _, bodies = self.send(conv, entry("gemini-interactions"), error, Reply("ok", {}))
            self.assertEqual(("previous_interaction_id" in bodies[0], "previous_interaction_id" in bodies[1]), (True, False))
        with self.assertRaises(RuntimeError):
            self.send(Conversation("", [user("q1")]), entry("gemini-interactions"), streams.Gone("404 model not found"))


class PartTest(unittest.TestCase):
    def test_a_file_of_utf8_text_goes_as_text_and_others_in_the_part_each_api_defines(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            note, image = Path(d, "n.md"), Path(d, "p.png")
            note.write_text("文字", encoding="utf-8")
            image.write_bytes(b"\x89PNG\r\n\x1a\n\x00\xff")
            kinds = {protocol: models.part(models.Media.of(image), protocol)["type"] for protocol in PROTOCOLS}
            texts = {models.part(models.Media.of(note), protocol)["text"] for protocol in PROTOCOLS}
        self.assertEqual(kinds, {"openai-responses": "input_image", "gemini-interactions": "image", "anthropic": "image"})
        self.assertEqual(texts, {"文字"})

    def test_a_file_of_utf8_text_goes_as_text_whatever_its_extension(self) -> None:
        # .diff gives no MIME type, and on Windows .ts gives a video type.
        with tempfile.TemporaryDirectory() as d:
            files = [Path(d, name) for name in ("c.diff", "s.ts")]
            for file in files:
                file.write_text("+ 改动", encoding="utf-8")
            texts = {models.part(models.Media.of(file), protocol)["text"] for file in files for protocol in PROTOCOLS}
        self.assertEqual(texts, {"+ 改动"})


if __name__ == "__main__":
    unittest.main()
