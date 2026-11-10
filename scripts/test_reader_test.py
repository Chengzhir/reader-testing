import io
import json
import unittest
from unittest import mock

import models
import reader_test


def capture(protocol, segments, **extra):
    """Run one call against a fake server and return the JSON body the client sent."""
    sent = {}

    class Response(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_post(entry, url, headers, body, timeout):
        sent.update(body)
        events = {"openai-responses": [{"type": "response.completed", "response": {"usage": {}}}],
                  "gemini-interactions": [{"event_type": "interaction.completed", "interaction": {"usage": {}}}],
                  "anthropic": [{"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {}}]}[protocol]
        return Response(b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events))

    entry = {"protocol": protocol, "base_url": "http://x/v1", "model": "m", "api_key": "k", **extra}
    with mock.patch.object(models, "_post", fake_post):
        models.call(entry, segments, "high")
    return sent

# A reader reply that quotes HTML without escaping the quotes, as argon did on the PR texts with class="slider round".
BROKEN = '{"bindings": [{"expression": "the slider", "means": "<span class="slider round"></span>"}]}'
FIXED = '{"bindings": [{"expression": "the slider", "means": "<span class=\\"slider round\\"></span>"}]}'


class AskJsonTest(unittest.TestCase):
    def test_broken_reply_is_asked_again(self):
        self.assertIn("raw", reader_test.parse(BROKEN))
        prompts = []
        replies = iter([BROKEN, FIXED])

        def fake_ask(kind, segments):
            prompts.append(list(segments))
            return next(replies), [{"prompt_tokens": 10}], None

        with mock.patch.object(reader_test, "ask", fake_ask):
            reply, usage = reader_test.ask_json("argon", [("读这个单元", True)])
        self.assertEqual(reply["bindings"][0]["means"], '<span class="slider round"></span>')
        self.assertEqual(len(prompts), 2)
        self.assertEqual(prompts[1][0], ("读这个单元", True))
        self.assertIn("不是合法的 JSON", prompts[1][-1][0])
        self.assertFalse(prompts[1][-1][1])
        self.assertEqual(usage, [{"prompt_tokens": 10}, {"prompt_tokens": 10}])

    def test_gives_up_with_raw_after_the_last_attempt(self):
        with mock.patch.object(reader_test, "ask", lambda kind, segments: (BROKEN, [], None)):
            self.assertEqual(reader_test.ask_json("argon", [("读这个单元", False)], attempts=2)[0], {"raw": BROKEN})


CLAUDE = {"protocol": "anthropic", "base_url": "http://x/v1", "model": "m", "api_key": "k", "effort": "xhigh"}


class RefusalTest(unittest.TestCase):
    def ask_with(self, first, second):
        calls = []

        def call(entry, segments, effort):
            calls.append("configured")
            return first

        def call_at_defaults(entry, segments):
            calls.append("defaults")
            return second

        with mock.patch.object(reader_test, "reader_entry", lambda name: CLAUDE), \
             mock.patch.object(models, "call", call), mock.patch.object(models, "call_at_defaults", call_at_defaults):
            reply, usage = reader_test.ask_json("claude", [("读这个单元", False)])
        return reply, calls

    def test_a_declined_request_is_sent_once_more_without_thinking_and_effort_and_noted(self):
        reply, calls = self.ask_with(("", {}, "reasoning_extraction"), ('{"answers": []}', {}, None))
        self.assertEqual(calls, ["configured", "defaults"])
        self.assertEqual(reply, {"answers": [], "refusal": {"category": "reasoning_extraction", "refused_again": False}})

    def test_a_second_refusal_ends_the_step_without_resending_the_same_request(self):
        reply, calls = self.ask_with(("", {}, "reasoning_extraction"), ("", {}, "reasoning_extraction"))
        self.assertEqual(calls, ["configured", "defaults"])
        self.assertEqual(reply["raw"], "refusal")
        self.assertTrue(reply["refusal"]["refused_again"])

    def test_the_category_comes_from_stop_details_and_the_fallback_drops_both_settings(self):
        sent = []

        class Response(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self, *a): return False

        def fake_post(entry, url, headers, body, timeout):
            sent.append(body)
            event = {"type": "message_delta", "delta": {"stop_reason": "refusal", "stop_details": {"type": "refusal", "category": "reasoning_extraction"}}}
            return Response(b"data: " + json.dumps(event).encode() + b"\n\n")

        with mock.patch.object(models, "_post", fake_post):
            self.assertEqual(models.call(CLAUDE, [("读", False)], "xhigh")[2], "reasoning_extraction")
            models.call_at_defaults(CLAUDE, [("读", False)])
        self.assertEqual((sent[0]["thinking"], sent[0]["output_config"]), ({"type": "adaptive"}, {"effort": "xhigh"}))
        self.assertNotIn("thinking", sent[1])
        self.assertNotIn("output_config", sent[1])


UNITS = ["第一句。", "第二句。", "第三句。", "第四句。", "第五句。"]


class WholeLayoutTest(unittest.TestCase):
    def test_readers_of_one_round_share_the_text_prefix(self):
        p1 = reader_test.whole_prompt(UNITS, "甲", {}, False)
        p2 = reader_test.whole_prompt(UNITS, "乙", {}, True)
        self.assertTrue(p1[0][0].startswith("下面是一篇文字的全文"))
        self.assertEqual(p1[0][0], p2[0][0])
        self.assertFalse(p1[0][1])
        self.assertTrue(p2[0][1])
        self.assertIn("甲", p1[1][0])
        self.assertFalse(p1[1][1])


class CacheLayoutTest(unittest.TestCase):
    def test_incremental_step_extends_the_previous_step_up_to_its_last_read_unit(self):
        p4 = reader_test.incremental_prompt(UNITS, "读者", 4)
        p5 = reader_test.incremental_prompt(UNITS, "读者", 5)
        # Step 5 repeats step 4's segments through unit 3, where step 4 put its breakpoint.
        self.assertEqual([t for t, _ in p5[:4]], [t for t, _ in p4[:4]])
        self.assertEqual([c for _, c in p4], [True, False, False, True, False])
        self.assertNotIn("4", p4[0][0])

    def test_first_step_caches_only_the_head(self):
        self.assertEqual([c for _, c in reader_test.incremental_prompt(UNITS, "读者", 1)], [True, False, False])

    def test_anthropic_marks_cached_segments_by_the_configured_ttl(self):
        segments = reader_test.incremental_prompt(UNITS, "读者", 3)
        for ttl, marker in [("1h", {"type": "ephemeral", "ttl": "1h"}), ("5m", {"type": "ephemeral"})]:
            body = capture("anthropic", segments, cache_ttl=ttl)
            self.assertEqual([b.get("cache_control") for b in body["messages"][0]["content"]], [marker, None, marker, None])
            self.assertTrue(body["stream"])

    def test_anthropic_without_cache_ttl_sends_no_breakpoint(self):
        body = capture("anthropic", reader_test.incremental_prompt(UNITS, "读者", 3))
        self.assertFalse(any("cache_control" in b for b in body["messages"][0]["content"]))

    def test_responses_and_interactions_get_one_joined_text_and_stream(self):
        segments = reader_test.incremental_prompt(UNITS, "读者", 3)
        r = capture("openai-responses", segments)
        self.assertEqual((r["input"], r["reasoning"], r["stream"]), (models.joined(segments), {"effort": "high"}, True))
        g = capture("gemini-interactions", segments)
        self.assertEqual((g["input"], g["generation_config"], g["stream"], g["store"]),
                         (models.joined(segments), {"thinking_level": "high"}, True, False))


OPEN_KEY = {"questions": [{"q": "槽的编号是什么？", "a": "数组下标"}], "open_questions": [{"q": "读完以后你还想问作者什么？"}]}


class OpenQuestionTest(unittest.TestCase):
    def test_whole_reader_answers_open_questions_after_the_structured_ones(self):
        head, tail = reader_test.whole_prompt(UNITS, "甲", OPEN_KEY, False)
        self.assertLess(head[0].index("槽的编号是什么？"), head[0].index("最后输出 opinions"))
        self.assertIn("1. 读完以后你还想问作者什么？", head[0])
        self.assertIn("单元编号", head[0])
        self.assertIn(reader_test.JUDGING_OPEN, tail[0])
        plain_head, plain_tail = reader_test.whole_prompt(UNITS, "甲", {"questions": OPEN_KEY["questions"]}, False)
        self.assertNotIn("opinions", plain_head[0] + plain_tail[0])

    def test_notes_reader_answers_them_at_recall_from_what_it_remembers(self):
        prompt = reader_test.recall_prompt("甲", ["槽按下标排列"], OPEN_KEY)
        self.assertIn("最后输出 opinions", prompt)
        self.assertIn("你记得的说法", prompt)
        self.assertNotIn("单元编号", prompt)
        self.assertIn(reader_test.JUDGING_OPEN, prompt)
        self.assertNotIn("opinions", reader_test.recall_prompt("甲", ["槽按下标排列"], {}))

    def test_review_reader_answers_only_the_questions_with_the_persona_last(self):
        head, tail = reader_test.review_prompt(UNITS, "甲", OPEN_KEY, False)
        for field in ("restatement", "bindings", "reread", "outside_knowledge"):
            self.assertNotIn(field, head[0] + tail[0])
        self.assertIn("槽的编号是什么？", head[0])
        self.assertIn("最后输出 opinions", head[0])
        self.assertTrue(tail[0].startswith("你的读者背景如下：\n甲"))
        self.assertEqual(head[0], reader_test.review_prompt(UNITS, "乙", OPEN_KEY, False)[0][0])

    def test_a_reader_prompt_from_the_config_follows_the_persona(self):
        self.assertEqual(reader_test.with_reader_prompt("甲", {"prompt": " 用自己的口吻。\n"}), "甲\n用自己的口吻。")
        self.assertEqual(reader_test.with_reader_prompt("甲", {}), "甲")

    def test_report_lists_every_reader_under_its_question(self):
        runs = [("out/a/whole-argon.json", {"steps": [{"k": "all", "reply": {"opinions": [{"n": 1, "a": "想问 flip 要不要关"}]}}]}),
                ("out/b/notes-claude.json", {"steps": [{"k": 1, "reply": {"bindings": []}}, {"k": "recall", "reply": {"opinions": [{"n": "1", "a": "无"}]}}]}),
                ("out/c/whole-claude.json", {"steps": [{"k": "all", "reply": {"raw": "not json"}}]})]
        self.assertEqual(reader_test.opinion_lines(OPEN_KEY, runs),
                         ["\nQ1: 读完以后你还想问作者什么？", "- out/a/whole-argon.json: 想问 flip 要不要关", "- out/b/notes-claude.json: 无"])


class UsageTest(unittest.TestCase):
    def test_usage_is_summed_across_steps_and_nested_fields(self):
        steps = [{"usage": [{"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 40}}]},
                 {"usage": [{"prompt_tokens": 50, "prompt_tokens_details": {"cached_tokens": 0}}, {"prompt_tokens": 50}]},
                 {"k": "old run without usage"}]
        line = reader_test.usage_line(steps)
        self.assertIn("calls=3", line)
        self.assertIn("prompt_tokens=200", line)
        self.assertIn("prompt_tokens_details.cached_tokens=40", line)


class SplitTest(unittest.TestCase):
    def test_list_number_stays_with_its_item(self):
        units = reader_test.split_units("On six paths:\n\n1. Image rects. They stay open.\n2. Converted frames.\n")
        self.assertEqual(units, ["On six paths:", "1. Image rects.", "They stay open.", "2. Converted frames."])

    def test_initials_do_not_end_a_sentence(self):
        units = reader_test.split_units("P.S. Since changes are reviewed here, e.g. this one. Next.\n")
        self.assertEqual(units, ["P.S. Since changes are reviewed here, e.g. this one.", "Next."])

    def test_issue_number_at_line_start_is_not_a_heading(self):
        units = reader_test.split_units("## Testing\n#230 builds on this PR. #231 conflicts.\n")
        self.assertEqual(units, ["## Testing", "#230 builds on this PR.", "#231 conflicts."])


if __name__ == "__main__":
    unittest.main()
