import contextlib
import json
import sys
import tempfile
import unittest
from collections.abc import Callable, Iterable, Iterator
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


def texts(segments: Iterable[Segment]) -> list[str]:
    """The text of segments that hold no file."""
    out: list[str] = []
    for piece, _ in segments:
        assert isinstance(piece, str)
        out.append(piece)
    return out


def sse(*events: Event) -> Callable[..., Iterator[Event]]:
    """A stand-in for models._sdk_events that streams events."""
    def fake(entry: Entry, body: dict[str, Any], timeout: float, started: list[str], on_start: Any = None) -> Iterator[Event]:
        yield from events
    return fake


ENDINGS: dict[WireProtocol, Event] = {
    "openai-responses": {"type": "response.completed", "response": {"usage": {}}},
    "gemini-interactions": {"event_type": "interaction.completed", "interaction": {"status": "completed", "usage": {}}},
    "anthropic": {"type": "message_stop"},
}
ANSWERS: dict[WireProtocol, Event] = {
    "openai-responses": {"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": "答"},
    "gemini-interactions": {"event_type": "step.delta", "index": 0, "delta": {"type": "text", "text": "答"}},
    "anthropic": {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "答"}},
}


def capture(protocol: WireProtocol, segments: list[Segment], effort: str | None = "high", **extra: Any) -> dict[str, Any]:
    """Run one call against a fake SDK and return the body handed to it."""
    sent: dict[str, Any] = {}

    def fake(entry: Entry, body: dict[str, Any], timeout: float, started: list[str], on_start: Any = None) -> Iterator[Event]:
        sent.update(body)
        yield from (ANSWERS[protocol], ENDINGS[protocol])

    with mock.patch.object(models, "_sdk_events", fake):
        models.call(entry(protocol, **extra), segments, effort)
    return sent


class StatusError(models.anthropic.AnthropicError):
    """An SDK error for an HTTP status, as the SDKs raise it."""

    def __init__(self, status_code: int) -> None:
        super().__init__("Insufficient user balance.")
        self.status_code = status_code


class StreamTest(unittest.TestCase):
    def test_a_stream_that_stops_before_its_closing_event_or_brings_no_text_is_a_failed_exchange(self) -> None:
        for protocol in ENDINGS:
            for events in [(), (ENDINGS[protocol],)]:
                with mock.patch.object(models, "_sdk_events", sse(*events)), self.assertRaises(models.Retryable):
                    models.call(entry(protocol), [("读", False)], None)

    def test_an_answer_stopped_at_the_output_limit_is_reported_and_not_returned(self) -> None:
        limits: dict[WireProtocol, list[Event]] = {
            "openai-responses": [{"type": "response.incomplete", "response": {"incomplete_details": {"reason": "max_output_tokens"}}}],
            "gemini-interactions": [{"event_type": "interaction.completed", "interaction": {"status": "incomplete"}}],
            "anthropic": [{"type": "message_delta", "delta": {"stop_reason": "max_tokens"}}, {"type": "message_stop"}],
        }
        for protocol, events in limits.items():
            with mock.patch.object(models, "_sdk_events", sse(*events)), self.assertRaises(models.Truncated):
                models.call(entry(protocol), [("读", False)], None)

    def test_a_cut_background_interaction_is_read_again_from_google_until_it_completes(self) -> None:
        created: Event = {"event_type": "interaction.created", "interaction": {"id": "ix"}}
        text: Event = {"event_type": "step.delta", "index": 1, "delta": {"type": "text", "text": "答"}}

        def cut(entry: Entry, body: dict[str, Any], timeout: float, started: list[str], on_start: Any = None) -> Iterator[Event]:
            started.append("ix")
            yield created
            raise models.GeminiNextGenAPIClientError("peer closed connection without sending complete message body")

        replays: list[str] = []

        def replay(entry: Entry, interaction_id: str, timeout: float) -> Iterator[Event]:
            replays.append(interaction_id)
            yield from (created, text)
            if len(replays) > 1:
                yield ENDINGS["gemini-interactions"]

        with mock.patch.object(models, "_sdk_events", cut), mock.patch.object(models, "_replay", replay), mock.patch.object(models.time, "sleep"):
            reply = models.call(entry("gemini-interactions"), [("读", False)], None)
            with mock.patch.object(models, "REPLAYS", 1), self.assertRaisesRegex(models.Retryable, "Interaction ix"):
                replays.clear()
                models.call(entry("gemini-interactions"), [("读", False)], None)
        self.assertEqual(reply.text, "答")

    def test_an_sdk_error_with_a_status_the_relay_may_not_return_again_is_retryable_and_others_are_not(self) -> None:
        for code, kind in [(502, models.Retryable), (403, RuntimeError)]:
            def failing(entry: Entry, body: dict[str, Any], timeout: float, started: list[str], on_start: Any = None, code: int = code) -> Iterator[Event]:
                raise StatusError(code)
            with mock.patch.object(models, "_sdk_events", failing), self.assertRaisesRegex(kind, "Insufficient"):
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
        self.assertIn("不是合法的 JSON", texts(prompt[-1:])[0])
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

        def fake(entry: Entry, body: dict[str, Any], timeout: float, started: list[str], on_start: Any = None) -> Iterator[Event]:
            sent.append(body)
            yield from (refusal, ENDINGS["anthropic"])

        with mock.patch.object(models, "_sdk_events", fake):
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
            prompts.extend(texts(segments[-1:]))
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
        self.assertEqual(len(p1), 2)
        self.assertTrue(str(p1[0][0]).startswith("下面是一份材料"))
        self.assertEqual(p1[0][0], p2[0][0])
        self.assertFalse(p1[0][1])
        self.assertTrue(p2[0][1])
        self.assertIn("甲", texts(p1)[1])
        self.assertFalse(p1[1][1])


class CacheLayoutTest(unittest.TestCase):
    def test_incremental_step_extends_the_previous_step_up_to_its_last_read_unit(self) -> None:
        p4 = reader_test.incremental_prompt(UNITS, "读者", 4)
        p5 = reader_test.incremental_prompt(UNITS, "读者", 5)
        # Step 5 repeats step 4's segments through unit 3, where step 4 put its breakpoint.
        self.assertEqual([t for t, _ in p5[:4]], [t for t, _ in p4[:4]])
        self.assertEqual([c for _, c in p4], [True, False, False, True, False])
        self.assertNotIn("4", texts(p4)[0])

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
        text = "".join(str(piece) for piece, _ in segments)
        r = capture("openai-responses", segments)
        self.assertEqual((r["input"], r["reasoning"], r["stream"]),
                         ([{"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}], {"effort": "high"}, True))
        g = capture("gemini-interactions", segments)
        self.assertEqual((g["input"], g["generation_config"], g["stream"], g["store"], g["background"]),
                         ([{"type": "user_input", "content": [{"type": "text", "text": text}]}],
                          {"max_output_tokens": models.GEMINI_MAX_OUTPUT, "thinking_level": "high"}, True, True, True))

    def test_no_effort_leaves_the_thinking_level_to_the_model(self) -> None:
        segments: list[Segment] = [("读", False)]
        self.assertNotIn("reasoning", capture("openai-responses", segments, effort=None))
        self.assertNotIn("thinking_level", capture("gemini-interactions", segments, effort=None)["generation_config"])


QUESTIONS: list[reader_test.Question] = [{"q": "槽的编号是什么？", "a": "数组下标"}]
OPEN_KEY: reader_test.Key = {"questions": QUESTIONS, "open_questions": [{"q": "读完以后你还想问作者什么？"}]}


class OpenQuestionTest(unittest.TestCase):
    def test_whole_reader_answers_open_questions_after_the_structured_ones(self) -> None:
        head, tail = texts(reader_test.whole_prompt(UNITS, "甲", OPEN_KEY, False))
        self.assertLess(head.index("槽的编号是什么？"), head.index("最后输出 opinions"))
        self.assertIn("1. 读完以后你还想问作者什么？", head)
        self.assertIn("单元编号", head)
        self.assertIn(reader_test.JUDGING_OPEN, tail)
        plain_head, plain_tail = texts(reader_test.whole_prompt(UNITS, "甲", {"questions": QUESTIONS}, False))
        self.assertNotIn("opinions", plain_head + plain_tail)

    def test_notes_reader_answers_them_at_recall_from_what_it_remembers(self) -> None:
        prompt = reader_test.recall_prompt("甲", ["槽按下标排列"], OPEN_KEY)
        self.assertIn("最后输出 opinions", prompt)
        self.assertIn("你记得的说法", prompt)
        self.assertNotIn("单元编号", prompt)
        self.assertIn(reader_test.JUDGING_OPEN, prompt)
        self.assertNotIn("opinions", reader_test.recall_prompt("甲", ["槽按下标排列"], {}))

    def test_review_reader_answers_only_the_questions_with_the_persona_last(self) -> None:
        head, tail = texts(reader_test.review_prompt(UNITS, "甲", OPEN_KEY, False))
        for field in ("restatement", "bindings", "reread", "outside_knowledge"):
            self.assertNotIn(field, head + tail)
        self.assertIn("槽的编号是什么？", head)
        self.assertIn("最后输出 opinions", head)
        self.assertTrue(tail.startswith("你的读者背景如下：\n甲"))
        self.assertEqual(head, texts(reader_test.review_prompt(UNITS, "乙", OPEN_KEY, False))[0])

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


class MediaTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.image = self.dir / "a.png"
        self.image.write_bytes(b"png")

    def test_an_image_line_naming_a_local_file_becomes_that_file_and_a_non_text_input_one_unit(self) -> None:
        units = reader_test.split_units("第一句。\n\n![图](a.png)\n\n![远程](https://x.example/y.png)\n", self.dir)
        self.assertEqual(units, ["第一句。", models.Media(str(self.image.resolve()), "image/png"), "![远程](https://x.example/y.png)"])
        with contextlib.chdir(self.dir), mock.patch.object(sys, "argv", ["reader_test.py", "split", "a.png", "--out", "units.json"]):
            reader_test.main()
            self.assertEqual(json.loads(Path("units.json").read_text()), [{"file": str(self.image.resolve())}])

    def test_whole_reading_sends_each_file_right_after_its_number(self) -> None:
        image = models.Media.of(self.image)
        head, file, rest, persona = reader_test.whole_prompt(["第一句。", image, "第三句。"], "甲", {}, True)
        self.assertEqual(head, ("下面是一份材料，按顺序分成带编号的单元：\n[1] 第一句。\n[2]（a.png）\n", False))
        self.assertEqual(file, (image, False))
        self.assertTrue(str(rest[0]).startswith("[3] 第三句。\n") and rest[1])
        self.assertIn("甲", str(persona[0]))
        self.assertIn(reader_test.VISUAL_BINDINGS + reader_test.VISUAL_FACTS, str(rest[0]))
        self.assertNotIn(reader_test.VISUAL_FACTS, texts(reader_test.whole_prompt(UNITS, "甲", {}, True))[0])

    def test_reading_unit_by_unit_takes_a_file_as_one_unit(self) -> None:
        image = models.Media.of(self.image)
        units: list[reader_test.Unit] = ["第一句。", image, "第三句。"]
        on_file = reader_test.incremental_prompt(units, "读者", 2)
        self.assertEqual([piece for piece, _ in on_file[1:]][:3], ["[1] 第一句。\n", "刚读到（第 2 个单元）：\n（a.png）\n", image])
        after = reader_test.incremental_prompt(units, "读者", 3)
        # The file closes the read part, so its end is where step 3 puts its breakpoint.
        self.assertEqual(after[1:4], [("[1] 第一句。\n", False), ("[2]（a.png）\n", False), (image, True)])
        self.assertIn(reader_test.VISUAL_FACTS, str(after[-1][0]))
        recalled = reader_test.notes_prompt(units, "读者", 3, ["笔记"], [2], 0, 5, 2)
        self.assertIn(image, [piece for piece, _ in recalled])
        self.assertEqual(len(texts(reader_test.notes_prompt(UNITS, "读者", 3, ["笔记"], [1], 0, 5, 2))), 2)

    def test_each_protocol_sends_a_file_in_the_content_part_its_api_defines(self) -> None:
        pdf, mp3, video = self.dir / "b.pdf", self.dir / "c.mp3", self.dir / "d.mp4"
        for path in (pdf, mp3, video):
            path.write_bytes(b"x")
        image = models.Media.of(self.image)
        self.assertEqual(models.part(image, "gemini-interactions"), {"type": "image", "mime_type": "image/png", "data": "cG5n"})
        self.assertEqual(models.part(models.Media.of(pdf), "gemini-interactions")["type"], "document")
        self.assertEqual(models.part(image, "anthropic")["source"], {"type": "base64", "media_type": "image/png", "data": "cG5n"})
        self.assertEqual(models.part(models.Media.of(pdf), "anthropic")["type"], "document")
        self.assertEqual(models.part(image, "openai-responses"), {"type": "input_image", "image_url": "data:image/png;base64,cG5n"})
        self.assertEqual(models.part(models.Media.of(mp3), "openai-responses")["input_audio"]["format"], "mp3")
        self.assertEqual(models.part(models.Media.of(pdf), "openai-responses")["filename"], "b.pdf")
        with self.assertRaisesRegex(ValueError, "video/mp4"):
            models.part(models.Media.of(video), "anthropic")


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
