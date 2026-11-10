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
import models
from consult import Message
from endpoints import Entry, WireProtocol
from models import Citation, Event


def entry(protocol: WireProtocol) -> Entry:
    return cast(Entry, {"protocol": protocol, "base_url": "http://x", "model": "m", "api_key": "k"})


GEMINI = entry("gemini-interactions")
SYSTEM: Message = {"role": "system", "text": "规则"}
Q1: Message = {"role": "user", "text": "q1"}
A1: Message = {"role": "assistant", "text": "a1"}
Q2: Message = {"role": "user", "text": "q2"}


class Response(io.BytesIO):
    def __enter__(self) -> "Response":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def read(protocol: WireProtocol, *events: Event) -> models.Reply:
    body = Response(b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events))
    with mock.patch.object(models, "_post", return_value=body):
        return models.stream(entry(protocol), {})


class SnapshotTest(unittest.TestCase):
    def test_a_sent_image_keeps_its_bytes_after_the_original_is_rewritten(self) -> None:
        # A poster re-rendered under the same name after it was sent must not change the earlier turn.
        with tempfile.TemporaryDirectory() as d:
            src, store = Path(d) / "poster.png", Path(d) / "consult_images"
            src.write_bytes(b"version 1")
            first = consult.snapshot(src, store)
            src.write_bytes(b"version 2")
            second = consult.snapshot(src, store)
            self.assertEqual(Path(first).read_bytes(), b"version 1")
            self.assertNotEqual(first, second)
            self.assertEqual(consult.snapshot(src, store), second)


class BodyTest(unittest.TestCase):
    def test_first_turn_sends_the_message_the_system_instruction_and_search(self) -> None:
        body = consult.interactions_body(GEMINI, [SYSTEM, Q1], "high", True)
        self.assertEqual(body["input"], [{"type": "user_input", "content": [{"type": "text", "text": "q1"}]}])
        self.assertEqual((body["system_instruction"], body["tools"]), ("规则", [{"type": "google_search"}]))
        self.assertTrue(body["store"])
        self.assertNotIn("previous_interaction_id", body)

    def test_later_turn_sends_only_the_new_message_and_the_system_instruction_again(self) -> None:
        body = consult.interactions_body(GEMINI, [SYSTEM, Q1, {"role": "assistant", "text": "a1", "model": "m", "interaction_id": "v1_a"}, Q2], "high", False)
        self.assertEqual(body["input"], [{"type": "user_input", "content": [{"type": "text", "text": "q2"}]}])
        self.assertEqual((body["previous_interaction_id"], body["system_instruction"]), ("v1_a", "规则"))
        self.assertNotIn("tools", body)

    def test_a_turn_answered_by_another_model_is_not_continued(self) -> None:
        conv: list[Message] = [Q1, {"role": "assistant", "text": "a1", "model": "other", "interaction_id": "v1_a"}, Q2]
        body = consult.interactions_body(GEMINI, conv, "high", False)
        self.assertNotIn("previous_interaction_id", body)
        self.assertEqual([step["type"] for step in body["input"]], ["user_input", "model_output", "user_input"])

    def test_a_conversation_without_a_stored_interaction_is_sent_whole(self) -> None:
        body = consult.interactions_body(GEMINI, [Q1, A1, Q2], "high", False)
        self.assertEqual(body["input"], [{"type": "user_input", "content": [{"type": "text", "text": "q1"}]},
                                         {"type": "model_output", "content": [{"type": "text", "text": "a1"}]},
                                         {"type": "user_input", "content": [{"type": "text", "text": "q2"}]}])
        self.assertNotIn("system_instruction", body)

    def test_other_protocols_resend_the_history_with_the_system_instruction_in_their_own_field(self) -> None:
        gpt = consult.history_body(entry("openai-responses"), [SYSTEM, Q1, A1, Q2], "high", True)
        self.assertEqual([m["role"] for m in gpt["input"]], ["user", "assistant", "user"])
        self.assertEqual((gpt["input"][1]["content"][0]["type"], gpt["instructions"], gpt["tools"]), ("output_text", "规则", [{"type": "web_search"}]))
        claude = consult.history_body(entry("anthropic"), [SYSTEM, Q1], "high", True)
        self.assertEqual((claude["system"], claude["tools"][0]["type"]), ("规则", "web_search_20250305"))

    def test_generate_content_resends_the_history_as_user_and_model_turns(self) -> None:
        body = consult.history_body(entry("gemini-generate"), [SYSTEM, Q1, A1, Q2], "high", True)
        self.assertEqual([c["role"] for c in body["contents"]], ["user", "model", "user"])
        self.assertEqual(body["contents"][1]["parts"], [{"text": "a1"}])
        self.assertEqual((body["systemInstruction"], body["tools"]), ({"parts": [{"text": "规则"}]}, [{"googleSearch": {}}]))
        self.assertEqual(body["generationConfig"], {"thinkingConfig": {"includeThoughts": True, "thinkingLevel": "high"}, "maxOutputTokens": models.GEMINI_MAX_OUTPUT})
        self.assertNotIn("model", body)

    def test_no_effort_leaves_the_thinking_settings_to_the_model(self) -> None:
        self.assertNotIn("thinking_level", consult.interactions_body(GEMINI, [Q1], None, False)["generation_config"])
        claude = consult.history_body(entry("anthropic"), [Q1], None, False)
        self.assertFalse({"thinking", "output_config", "system", "tools"} & claude.keys())


class CitationTest(unittest.TestCase):
    def test_google_gives_byte_offsets_within_each_step(self) -> None:
        reply = read("gemini-interactions",
                     {"event_type": "step.delta", "index": 0, "delta": {"type": "text", "text": "甲乙。丙丁。"}},
                     {"event_type": "step.delta", "index": 0, "delta": {"type": "text_annotation_delta", "annotations": [
                         {"type": "url_citation", "url": "https://a.example/", "title": "a", "end_index": 9}]}},
                     {"event_type": "interaction.completed", "interaction": {"usage": {}}})
        self.assertEqual((reply.text, reply.citations), ("甲乙。丙丁。", (Citation(3, "https://a.example/", "a"),)))

    def test_openai_gives_character_offsets_within_each_message(self) -> None:
        reply = read("openai-responses",
                     {"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": "先搜索。"},
                     {"type": "response.output_item.added", "output_index": 1, "item": {"type": "web_search_call"}},
                     {"type": "response.output_text.delta", "output_index": 2, "content_index": 0, "delta": "答案是三。"},
                     {"type": "response.output_text.annotation.added", "output_index": 2, "content_index": 0,
                      "annotation": {"type": "url_citation", "url": "https://b.example/", "title": "b", "end_index": 5}},
                     {"type": "response.completed", "response": {"usage": {}}})
        self.assertEqual((reply.text, reply.searches), ("先搜索。\n\n答案是三。", 1))
        self.assertEqual(reply.citations, (Citation(11, "https://b.example/", "b"),))

    def test_generate_content_gives_byte_offsets_across_the_answer_and_skips_thoughts(self) -> None:
        grounding = {"webSearchQueries": ["q1", "q2"], "groundingChunks": [{"web": {"uri": "https://d.example/", "title": "d"}}],
                     "groundingSupports": [{"segment": {"endIndex": 9}, "groundingChunkIndices": [0]}]}
        reply = read("gemini-generate",
                     {"candidates": [{"content": {"parts": [{"text": "想一想", "thought": True}, {"text": "甲乙。"}]}}]},
                     {"candidates": [{"content": {"parts": [{"text": "丙丁。"}]}, "finishReason": "STOP", "groundingMetadata": grounding}],
                      "usageMetadata": {"totalTokenCount": 9}})
        self.assertEqual((reply.text, reply.searches, reply.usage), ("甲乙。丙丁。", 2, {"totalTokenCount": 9}))
        self.assertEqual(reply.citations, (Citation(3, "https://d.example/", "d"),))

    def test_an_error_agent_platform_prints_over_several_lines_fails_the_exchange_with_its_message(self) -> None:
        body = (b'data: {"candidates": [{"content": {"parts": [{"text": "\\u7532"}]}}]}\n\n'
                b'[{\n  "error": {\n    "code": 503,\n    "message": "The service is currently unavailable."\n  }\n}\n]\n')
        with mock.patch.object(models, "_post", return_value=Response(body)), self.assertRaisesRegex(models.Retryable, "currently unavailable"):
            models.stream(entry("gemini-generate"), {})

    def test_generate_content_without_a_normal_finish_is_a_failed_exchange(self) -> None:
        for ending in [{}, {"finishReason": "SAFETY"}]:
            with self.assertRaises(models.Retryable):
                read("gemini-generate", {"candidates": [{"content": {"parts": [{"text": "甲"}]}} | ending]})

    def test_anthropic_cites_the_whole_text_block(self) -> None:
        reply = read("anthropic",
                     {"type": "content_block_start", "index": 0, "content_block": {"type": "server_tool_use", "name": "web_search"}},
                     {"type": "content_block_delta", "index": 2, "delta": {"type": "text_delta", "text": "据官网，"}},
                     {"type": "content_block_delta", "index": 3, "delta": {"type": "citations_delta", "citation": {"url": "https://c.example/", "title": "c"}}},
                     {"type": "content_block_delta", "index": 3, "delta": {"type": "text_delta", "text": "版本是 3.15。"}},
                     {"type": "message_stop"})
        self.assertEqual((reply.text, reply.searches), ("据官网，版本是 3.15。", 1))
        self.assertEqual(reply.citations, (Citation(13, "https://c.example/", "c"),))

    def test_sources_are_numbered_once_per_page_and_marked_after_each_passage(self) -> None:
        citations = [Citation(3, "https://r/1", "a"), Citation(6, "https://r/2", "b"), Citation(6, "https://r/1", "a")]
        text = consult.with_sources("甲乙。丙丁。", citations, {"https://r/1": "https://a.example/"})
        self.assertEqual(text, "甲乙。[1]丙丁。[1,2]\n\n来源：\n1. a https://a.example/\n2. b https://r/2\n")
        self.assertEqual(consult.with_sources("无来源", [], {}), "无来源")


class StyleTest(unittest.TestCase):
    def test_the_request_carries_the_rules_the_context_and_the_text(self) -> None:
        request = consult.style_request("规则正文\n", "待审正文\n", "读者是同事")
        self.assertLess(request.index("规则正文"), request.index("读者是同事"))
        self.assertLess(request.index("读者是同事"), request.index("待审正文"))
        self.assertNotIn("写作背景", consult.style_request("规则", "正文", None))


def run(*argv: str, replies: list[models.Reply]) -> list[dict[str, Any]]:
    sent: list[dict[str, Any]] = []
    queue = iter(replies)

    def stream(entry: Entry, body: dict[str, Any]) -> models.Reply:
        sent.append(body)
        return next(queue)

    with mock.patch.object(models, "stream", stream), mock.patch.object(sys, "argv", ["consult.py", *argv]):
        consult.main()
    return sent


class MainTest(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(contextlib.chdir(self.enterContext(tempfile.TemporaryDirectory())))
        Path("reader-testing.json").write_text(json.dumps({"readers": {"gemini": GEMINI | {"effort": "medium", "chat_effort": "high"}}}))
        Path("m.md").write_text("问题")
        Path("s.md").write_text("系统指令")

    def test_the_chat_effort_applies_and_a_declined_turn_is_not_saved(self) -> None:
        sent = run("ask", "--system", "s.md", "c", "m.md", replies=[models.Reply("答", {}, interaction_id="v1")])
        with self.assertRaisesRegex(SystemExit, "安全分类器"):
            run("ask", "c", "m.md", replies=[models.Reply("", {}, refusal="reasoning_extraction")])
        conv = json.loads(Path("conv_c.json").read_text())
        self.assertEqual((sent[0]["generation_config"], sent[0]["system_instruction"]), ({"max_output_tokens": models.GEMINI_MAX_OUTPUT, "thinking_level": "high"}, "系统指令"))
        self.assertEqual([m["role"] for m in conv], ["system", "user", "assistant"])

    def test_a_model_chosen_for_one_turn_is_sent_and_recorded_with_the_answer(self) -> None:
        sent = run("ask", "--model", "other", "c", "m.md", replies=[models.Reply("答", {}, interaction_id="v1")])
        self.assertEqual(sent[0]["model"], "other")
        self.assertEqual(json.loads(Path("conv_c.json").read_text())[-1]["model"], "other")

    def test_a_style_review_starts_a_new_conversation_only(self) -> None:
        Path("t.md").write_text("待审")
        Path("r.md").write_text("规则")
        sent = run("style", "--rules", "r.md", "--system", "none", "s", "t.md", replies=[models.Reply("意见", {})])
        self.assertIn("待审", sent[0]["input"][0]["content"][0]["text"])
        self.assertNotIn("system_instruction", sent[0])
        with self.assertRaisesRegex(SystemExit, "已存在"):
            run("style", "s", "t.md", replies=[])

    def test_the_saved_reply_lists_its_sources(self) -> None:
        reply = models.Reply("答。", {}, citations=(Citation(2, "https://a.example/", "a"),))
        run("ask", "c", "m.md", replies=[reply])
        self.assertEqual(Path("reply_c_1.md").read_text(), "答。[1]\n\n来源：\n1. a https://a.example/\n")
        self.assertEqual(json.loads(Path("conv_c.json").read_text())[-1]["text"], "答。")


if __name__ == "__main__":
    unittest.main()
