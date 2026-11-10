import contextlib
import io
import json
import sys
import tempfile
import unittest
import urllib.error
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast
from unittest import mock

import models
import reader_test
from endpoints import Entry, WireProtocol
from models import Event, Reply, Segment

UNITS = ["第一句。", "第二句。", "第三句。", "第四句。", "第五句。"]


def entry(protocol: WireProtocol, **extra: Any) -> Entry:
    return cast(Entry, {"protocol": protocol, "base_url": "http://x/v1", "model": "m", "api_key": "k", **extra})


class Response(io.BytesIO):
    def __enter__(self) -> "Response":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


def sse(*events: Event) -> Response:
    return Response(b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events))


ENDINGS: dict[WireProtocol, Event] = {
    "openai-responses": {"type": "response.completed", "response": {"usage": {}}},
    "gemini-interactions": {"event_type": "interaction.completed", "interaction": {"usage": {}}},
    "gemini-generate": {"candidates": [{"finishReason": "STOP"}]},
    "anthropic": {"type": "message_stop"},
}


def capture(protocol: WireProtocol, segments: list[Segment], effort: str | None = "high", **extra: Any) -> dict[str, Any]:
    """Run one call against a fake server and return the JSON body the client sent."""
    sent: dict[str, Any] = {}

    def fake_post(entry: Entry, url: str, headers: dict[str, str], body: dict[str, Any], timeout: float) -> Response:
        sent.update(body)
        return sse(ENDINGS[protocol])

    with mock.patch.object(models, "_post", fake_post):
        models.call(entry(protocol, **extra), segments, effort)
    return sent


class StreamTest(unittest.TestCase):
    def test_a_stream_that_stops_before_its_closing_event_is_a_failed_exchange(self) -> None:
        for protocol in ENDINGS:
            with mock.patch.object(models, "_post", return_value=sse()), self.assertRaises(models.Retryable):
                models.call(entry(protocol), [("读", False)], None)

    def test_an_answer_stopped_at_the_output_limit_is_reported_and_not_returned(self) -> None:
        limits: dict[WireProtocol, list[Event]] = {
            "openai-responses": [{"type": "response.incomplete", "response": {"incomplete_details": {"reason": "max_output_tokens"}}}],
            "gemini-interactions": [{"event_type": "interaction.completed", "interaction": {"status": "incomplete"}}],
            "gemini-generate": [{"candidates": [{"finishReason": "MAX_TOKENS"}]}],
            "anthropic": [{"type": "message_delta", "delta": {"stop_reason": "max_tokens"}}, {"type": "message_stop"}],
        }
        for protocol, events in limits.items():
            with mock.patch.object(models, "_post", return_value=sse(*events)), self.assertRaises(models.Truncated):
                models.call(entry(protocol), [("读", False)], None)

    def test_an_answer_at_the_decode_limit_goes_on_from_googles_token(self) -> None:
        first: dict[WireProtocol, Event] = {
            "gemini-interactions": {"event_type": "interaction.completed", "interaction": {"id": "hop-1", "status": "requires_continuation", "continuation_token": "tok", "usage": {"total_output_tokens": 1}}},
            "gemini-generate": {"candidates": [{"finishReason": "CONTINUATION"}], "continuationToken": "tok", "usageMetadata": {"candidatesTokenCount": 1}},
        }
        last: dict[WireProtocol, Event] = {
            "gemini-interactions": {"event_type": "interaction.completed", "interaction": {"id": "hop-2", "status": "completed", "usage": {"total_output_tokens": 3}}},
            "gemini-generate": {"candidates": [{"finishReason": "STOP"}], "usageMetadata": {"candidatesTokenCount": 2}},
        }
        text: dict[WireProtocol, Callable[[str], Event]] = {
            "gemini-interactions": lambda t: {"event_type": "step.delta", "index": 1, "delta": {"type": "text", "text": t}},
            "gemini-generate": lambda t: {"candidates": [{"content": {"parts": [{"text": t}]}}]},
        }
        cases: list[tuple[WireProtocol, bool | None]] = [("gemini-interactions", True), ("gemini-interactions", False), ("gemini-generate", None)]
        for protocol, store in cases:
            sent: list[dict[str, Any]] = []
            queue = iter([sse(text[protocol]("前半"), first[protocol]), sse(text[protocol]("后半"), last[protocol])])

            def fake_post(entry: Entry, url: str, headers: dict[str, str], body: dict[str, Any], timeout: float) -> Response:
                sent.append(body)
                return next(queue)

            body = models.one_turn_body(entry(protocol), [("读", False)], None) | ({} if store is None else {"store": store})
            with mock.patch.object(models, "_post", fake_post):
                reply = models.stream(entry(protocol), body)
            self.assertEqual(reply.text, "前半后半")
            match protocol, store:
                case "gemini-interactions", True:
                    self.assertEqual(sent[1], {k: v for k, v in body.items() if k != "input"} | {"previous_interaction_id": "hop-1", "continuation_token": "tok"})
                    self.assertEqual(reply.usage, {"total_output_tokens": 3})
                case "gemini-interactions", _:
                    self.assertEqual(sent[1], body | {"continuation_token": "tok"})
                case _:
                    self.assertEqual(sent[1], body | {"continuationToken": "tok"})
                    self.assertEqual(reply.usage, {"candidatesTokenCount": 3})

    def test_a_bare_json_error_line_from_google_fails_the_exchange_with_its_message(self) -> None:
        body = (b'data: {"event_type": "interaction.created", "interaction": {"id": "i"}}\n\n'
                b'{"error":{"message":"Request blocked due to copyright/recitation content.","code":"recitation"}}\n')
        with mock.patch.object(models, "_post", return_value=Response(body)), self.assertRaisesRegex(models.Retryable, "recitation"):
            models.call(entry("gemini-interactions"), [("读", False)], None)

    def test_a_status_the_relay_may_not_return_again_is_retryable_and_others_are_not(self) -> None:
        for code, kind in [(502, models.Retryable), (403, RuntimeError)]:
            failure = urllib.error.HTTPError("http://x", code, "status", cast(Any, {}), io.BytesIO(b'{"error": "Insufficient user balance."}'))
            with mock.patch.object(models, "_post", side_effect=failure), self.assertRaisesRegex(kind, f"HTTP {code}: .*Insufficient"):
                models.call(entry("anthropic"), [("读", False)], None)


# A reader reply that quotes HTML without escaping the quotes, as argon did on the PR texts with class="slider round".
BROKEN = '{"bindings": [{"expression": "the slider", "means": "<span class="slider round"></span>"}]}'
FIXED = '{"bindings": [{"expression": "the slider", "means": "<span class=\\"slider round\\"></span>"}]}'
CLAUDE = entry("anthropic", effort="xhigh")
DECLINED = Reply("", {}, refusal="reasoning_extraction")

type Call = tuple[str | None, list[Segment]]


def ask_with(*outcomes: Reply | Exception, reader: Entry = CLAUDE) -> tuple[tuple[reader_test.Parsed, list[models.Usage]], list[Call]]:
    """ask_json against scripted call outcomes, a Reply or an exception to raise; returns the result and each call."""
    calls: list[Call] = []
    queue = iter(outcomes)

    def call(entry: Entry, segments: list[Segment], effort: str | None) -> Reply:
        calls.append((effort, list(segments)))
        outcome = next(queue)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    with mock.patch.object(models, "call", call), mock.patch.object(reader_test.time, "sleep"):
        result = reader_test.ask_json(reader, [("读这个单元", True)])
    return result, calls


class AskJsonTest(unittest.TestCase):
    def test_broken_reply_is_asked_again(self) -> None:
        self.assertIn("raw", reader_test.parse(BROKEN))
        (reply, usage), calls = ask_with(Reply(BROKEN, {"input_tokens": 10}), Reply(FIXED, {"input_tokens": 10}))
        self.assertEqual(reply["bindings"][0]["means"], '<span class="slider round"></span>')
        prompt = calls[1][1]
        self.assertEqual(prompt[0], ("读这个单元", True))
        self.assertIn("不是合法的 JSON", prompt[-1][0])
        self.assertFalse(prompt[-1][1])
        self.assertEqual(usage, [{"input_tokens": 10}, {"input_tokens": 10}])

    def test_gives_up_with_raw_after_the_last_repair(self) -> None:
        with mock.patch.object(reader_test, "REPAIRS", 1):
            (reply, _), calls = ask_with(Reply(BROKEN, {}), Reply(BROKEN, {}))
        self.assertEqual((reply, len(calls)), ({"raw": BROKEN}, 2))

    def test_a_failed_exchange_is_sent_again_unchanged_and_the_third_failure_ends_the_run(self) -> None:
        (reply, usage), calls = ask_with(models.Retryable("reset"), Reply('{"answers": []}', {"n": 1}))
        self.assertEqual((reply, usage), ({"answers": []}, [{"n": 1}]))
        self.assertEqual(calls[0], calls[1])
        with self.assertRaisesRegex(SystemExit, "reset"):
            ask_with(*[models.Retryable("reset")] * 3)

    def test_a_request_the_upstream_rejects_ends_the_run_without_a_resend(self) -> None:
        with self.assertRaisesRegex(SystemExit, "HTTP 403"):
            ask_with(RuntimeError("HTTP 403: balance"))


class RefusalTest(unittest.TestCase):
    def test_a_declined_request_is_recorded_and_not_sent_again(self) -> None:
        (reply, _), calls = ask_with(DECLINED)
        self.assertEqual((reply, len(calls)), ({"raw": "refusal", "refusal": "reasoning_extraction"}, 1))

    def run_reader(self, mode: str, replies: list[reader_test.Parsed], *flags: str) -> tuple[list[Entry], dict[str, Any], str]:
        """run() over three units with scripted replies; returns each step's entry, the saved result and the exit message."""
        seen: list[Entry] = []
        queue = iter(replies)

        def ask_json(entry: Entry, segments: list[Segment]) -> tuple[reader_test.Parsed, list[models.Usage]]:
            seen.append(entry)
            return next(queue), [{}]

        with tempfile.TemporaryDirectory() as d, contextlib.chdir(d):
            Path("units.json").write_text(json.dumps(UNITS[:3]))
            Path("p.txt").write_text("读者")
            argv = ["reader_test.py", "run", "--units", "units.json", "--persona", "p.txt", "--mode", mode, "--reader", "claude", "--out", "out", *flags]
            with mock.patch.object(reader_test.endpoints, "load", return_value={}), \
                 mock.patch.object(reader_test.endpoints, "reader", return_value=dict(CLAUDE)), \
                 mock.patch.object(reader_test, "ask_json", ask_json), mock.patch.object(sys, "argv", argv):
                message = ""
                try:
                    reader_test.main()
                except SystemExit as e:
                    message = str(e)
            saved = json.loads(Path(f"out/{mode}-m.json").read_text())
        return seen, saved, message

    def test_a_refusal_stops_the_notes_reader_and_ends_the_run_with_the_options(self) -> None:
        _, saved, message = self.run_reader("notes", [{"notes": ["一"]}, {"raw": "refusal", "refusal": "cyber"}])
        self.assertEqual([s["k"] for s in saved["steps"]], [1, 2])
        self.assertIn("类别为 cyber", message)
        self.assertIn("停在第 2 个单元", message)
        self.assertIn(reader_test.DECLINED_ADVICE, message)

    def test_effort_default_leaves_the_thinking_settings_out(self) -> None:
        seen, _, message = self.run_reader("whole", [{"answers": []}], "--effort", "default")
        self.assertEqual((seen[0].get("effort"), message), (None, ""))

    def test_the_category_comes_from_stop_details_and_no_effort_leaves_both_settings_out(self) -> None:
        sent: list[dict[str, Any]] = []
        refusal: Event = {"type": "message_delta", "delta": {"stop_reason": "refusal", "stop_details": {"type": "refusal", "category": "reasoning_extraction"}}}

        def fake_post(entry: Entry, url: str, headers: dict[str, str], body: dict[str, Any], timeout: float) -> Response:
            sent.append(body)
            return sse(refusal, ENDINGS["anthropic"])

        with mock.patch.object(models, "_post", fake_post):
            self.assertEqual(models.call(CLAUDE, [("读", False)], "xhigh").refusal, "reasoning_extraction")
            models.call(CLAUDE, [("读", False)], None)
        self.assertEqual((sent[0]["thinking"], sent[0]["output_config"]), ({"type": "adaptive"}, {"effort": "xhigh"}))
        self.assertNotIn("thinking", sent[1])
        self.assertNotIn("output_config", sent[1])


class NotesStepTest(unittest.TestCase):
    def run_step(self, k: int, *replies: reader_test.Parsed) -> tuple[reader_test.Step, list[str]]:
        prompts: list[str] = []
        queue = iter(replies)

        def ask_json(entry: Entry, segments: list[Segment]) -> tuple[reader_test.Parsed, list[models.Usage]]:
            prompts.append(segments[-1][0])
            return next(queue), [{}]

        with mock.patch.object(reader_test, "ask_json", ask_json):
            return reader_test.notes_step(CLAUDE, UNITS, "读者", k, ["笔记"], 2, 5), prompts

    def test_lookup_is_granted_within_the_budget_and_its_reason_kept(self) -> None:
        step, prompts = self.run_step(4, {"lookback": [1, 1, 3, 9], "why": "找主语"}, {"notes": []})
        self.assertEqual((step["reply"], step.get("lookback"), step.get("why")), ({"notes": []}, [1, 3], ["找主语"]))
        self.assertIn("这一步还能申请 2 个单元", prompts[0])
        self.assertIn("这一步不能申请查阅", prompts[1])
        self.assertIn("你申请查阅的单元：\n[1] 第一句。\n[3] 第三句。", prompts[1])

    def test_a_request_for_nothing_new_withdraws_the_offer_once(self) -> None:
        step, prompts = self.run_step(3, {"lookback": [1]}, {"lookback": [1]}, {"lookback": [2]})
        self.assertEqual((step.get("lookback"), step["reply"], len(prompts)), ([1], {"lookback": [2]}, 3))
        self.assertIn("这一步还能申请 1 个单元", prompts[1])
        self.assertIn("这一步不能申请查阅", prompts[2])

    def test_the_first_unit_offers_no_lookup(self) -> None:
        step, prompts = self.run_step(1, {"notes": []})
        self.assertEqual(step.get("lookback"), [])
        self.assertIn("这一步不能申请查阅", prompts[0])


class WholeLayoutTest(unittest.TestCase):
    def test_readers_of_one_round_share_the_text_prefix(self) -> None:
        p1 = reader_test.whole_prompt(UNITS, "甲", {}, False)
        p2 = reader_test.whole_prompt(UNITS, "乙", {}, True)
        self.assertTrue(p1[0][0].startswith("下面是一篇文字的全文"))
        self.assertEqual(p1[0][0], p2[0][0])
        self.assertFalse(p1[0][1])
        self.assertTrue(p2[0][1])
        self.assertIn("甲", p1[1][0])
        self.assertFalse(p1[1][1])


class CacheLayoutTest(unittest.TestCase):
    def test_incremental_step_extends_the_previous_step_up_to_its_last_read_unit(self) -> None:
        p4 = reader_test.incremental_prompt(UNITS, "读者", 4)
        p5 = reader_test.incremental_prompt(UNITS, "读者", 5)
        # Step 5 repeats step 4's segments through unit 3, where step 4 put its breakpoint.
        self.assertEqual([t for t, _ in p5[:4]], [t for t, _ in p4[:4]])
        self.assertEqual([c for _, c in p4], [True, False, False, True, False])
        self.assertNotIn("4", p4[0][0])

    def test_first_step_caches_only_the_head(self) -> None:
        self.assertEqual([c for _, c in reader_test.incremental_prompt(UNITS, "读者", 1)], [True, False, False])

    def test_anthropic_marks_cached_segments_by_the_configured_ttl(self) -> None:
        segments = reader_test.incremental_prompt(UNITS, "读者", 3)
        for ttl, marker in [("1h", {"type": "ephemeral", "ttl": "1h"}), ("5m", {"type": "ephemeral"})]:
            body = capture("anthropic", segments, cache_ttl=ttl)
            self.assertEqual([b.get("cache_control") for b in body["messages"][0]["content"]], [marker, None, marker, None])
            self.assertTrue(body["stream"])

    def test_anthropic_without_cache_ttl_sends_no_breakpoint(self) -> None:
        body = capture("anthropic", reader_test.incremental_prompt(UNITS, "读者", 3))
        self.assertFalse(any("cache_control" in b for b in body["messages"][0]["content"]))

    def test_responses_and_interactions_get_one_joined_text_and_stream(self) -> None:
        segments = reader_test.incremental_prompt(UNITS, "读者", 3)
        r = capture("openai-responses", segments)
        self.assertEqual((r["input"], r["reasoning"], r["stream"]), (models.joined(segments), {"effort": "high"}, True))
        g = capture("gemini-interactions", segments)
        self.assertEqual((g["input"], g["generation_config"], g["stream"], g["store"]),
                         (models.joined(segments), {"max_output_tokens": models.GEMINI_MAX_OUTPUT, "thinking_level": "high"}, True, False))

    def test_no_effort_leaves_the_thinking_level_to_the_model(self) -> None:
        segments: list[Segment] = [("读", False)]
        self.assertNotIn("reasoning", capture("openai-responses", segments, effort=None))
        self.assertNotIn("thinking_level", capture("gemini-interactions", segments, effort=None)["generation_config"])
        self.assertEqual(capture("gemini-generate", segments, effort=None)["generationConfig"], {"thinkingConfig": {"includeThoughts": True}, "maxOutputTokens": models.GEMINI_MAX_OUTPUT})

    def test_generate_sends_one_user_turn_and_names_the_model_only_in_the_url(self) -> None:
        sent: dict[str, Any] = {}

        def fake_post(entry: Entry, url: str, headers: dict[str, str], body: dict[str, Any], timeout: float) -> Response:
            sent.update(body, url=url)
            return sse(ENDINGS["gemini-generate"])

        with mock.patch.object(models, "_post", fake_post):
            models.call(entry("gemini-generate"), [("甲", True), ("乙", False)], "high")
        self.assertEqual(sent["contents"], [{"role": "user", "parts": [{"text": "甲乙"}]}])
        self.assertEqual(sent["generationConfig"], {"thinkingConfig": {"includeThoughts": True, "thinkingLevel": "high"}, "maxOutputTokens": models.GEMINI_MAX_OUTPUT})
        self.assertEqual(sent["url"], "http://x/v1/publishers/google/models/m:streamGenerateContent?alt=sse")
        self.assertNotIn("model", sent)


QUESTIONS: list[reader_test.Question] = [{"q": "槽的编号是什么？", "a": "数组下标"}]
OPEN_KEY: reader_test.Key = {"questions": QUESTIONS, "open_questions": [{"q": "读完以后你还想问作者什么？"}]}


class OpenQuestionTest(unittest.TestCase):
    def test_whole_reader_answers_open_questions_after_the_structured_ones(self) -> None:
        head, tail = reader_test.whole_prompt(UNITS, "甲", OPEN_KEY, False)
        self.assertLess(head[0].index("槽的编号是什么？"), head[0].index("最后输出 opinions"))
        self.assertIn("1. 读完以后你还想问作者什么？", head[0])
        self.assertIn("单元编号", head[0])
        self.assertIn(reader_test.JUDGING_OPEN, tail[0])
        plain_head, plain_tail = reader_test.whole_prompt(UNITS, "甲", {"questions": QUESTIONS}, False)
        self.assertNotIn("opinions", plain_head[0] + plain_tail[0])

    def test_notes_reader_answers_them_at_recall_from_what_it_remembers(self) -> None:
        prompt = reader_test.recall_prompt("甲", ["槽按下标排列"], OPEN_KEY)
        self.assertIn("最后输出 opinions", prompt)
        self.assertIn("你记得的说法", prompt)
        self.assertNotIn("单元编号", prompt)
        self.assertIn(reader_test.JUDGING_OPEN, prompt)
        self.assertNotIn("opinions", reader_test.recall_prompt("甲", ["槽按下标排列"], {}))

    def test_review_reader_answers_only_the_questions_with_the_persona_last(self) -> None:
        head, tail = reader_test.review_prompt(UNITS, "甲", OPEN_KEY, False)
        for field in ("restatement", "bindings", "reread", "outside_knowledge"):
            self.assertNotIn(field, head[0] + tail[0])
        self.assertIn("槽的编号是什么？", head[0])
        self.assertIn("最后输出 opinions", head[0])
        self.assertTrue(tail[0].startswith("你的读者背景如下：\n甲"))
        self.assertEqual(head[0], reader_test.review_prompt(UNITS, "乙", OPEN_KEY, False)[0][0])

    def test_a_reader_prompt_from_the_config_follows_the_persona(self) -> None:
        self.assertEqual(reader_test.with_reader_prompt("甲", entry("openai-responses", prompt=" 用自己的口吻。\n")), "甲\n用自己的口吻。")
        self.assertEqual(reader_test.with_reader_prompt("甲", entry("openai-responses")), "甲")

    def test_report_lists_every_reader_under_its_question(self) -> None:
        runs: list[tuple[str, dict[str, Any]]] = [
            ("out/a/whole-argon.json", {"steps": [{"k": "all", "reply": {"opinions": [{"n": 1, "a": "想问 flip 要不要关"}]}}]}),
            ("out/b/notes-claude.json", {"steps": [{"k": 1, "reply": {"bindings": []}}, {"k": "recall", "reply": {"opinions": [{"n": "1", "a": "无"}]}}]}),
            ("out/c/whole-claude.json", {"steps": [{"k": "all", "reply": {"raw": "not json"}}]}),
        ]
        self.assertEqual(reader_test.opinion_lines(OPEN_KEY, runs),
                         ["\nQ1: 读完以后你还想问作者什么？", "- out/a/whole-argon.json: 想问 flip 要不要关", "- out/b/notes-claude.json: 无"])


class UsageTest(unittest.TestCase):
    def test_usage_is_summed_across_steps_and_nested_fields(self) -> None:
        steps: list[dict[str, Any]] = [
            {"usage": [{"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 40}}]},
            {"usage": [{"prompt_tokens": 50, "prompt_tokens_details": {"cached_tokens": 0}}, {"prompt_tokens": 50}]},
            {"usage": [{"attribution": {"items": {"msg_1": {"input_tokens": 7}}}}]},
            {"k": "old run without usage"},
        ]
        line = reader_test.usage_line(steps)
        self.assertIn("calls=4", line)
        self.assertIn("prompt_tokens=200", line)
        self.assertIn("prompt_tokens_details.cached_tokens=40", line)
        self.assertNotIn("msg_1", line)


class SplitTest(unittest.TestCase):
    def test_list_number_stays_with_its_item(self) -> None:
        units = reader_test.split_units("On six paths:\n\n1. Image rects. They stay open.\n2. Converted frames.\n")
        self.assertEqual(units, ["On six paths:", "1. Image rects.", "They stay open.", "2. Converted frames."])

    def test_initials_do_not_end_a_sentence(self) -> None:
        units = reader_test.split_units("P.S. Since changes are reviewed here, e.g. this one. Next.\n")
        self.assertEqual(units, ["P.S. Since changes are reviewed here, e.g. this one.", "Next."])

    def test_issue_number_at_line_start_is_not_a_heading(self) -> None:
        units = reader_test.split_units("## Testing\n#230 builds on this PR. #231 conflicts.\n")
        self.assertEqual(units, ["## Testing", "#230 builds on this PR.", "#231 conflicts."])


if __name__ == "__main__":
    unittest.main()
