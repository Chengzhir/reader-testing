# These tests check how models classifies errors and answers, which it does in private functions and classes.
# pyright: reportPrivateUsage=false
import tempfile
import unittest
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import models
from endpoints import Entry, WireProtocol
from models import Citation, Conversation, Event, Reply, Turn

BASE = "http://x/v1"


def entry(protocol: WireProtocol, base_url: str = BASE, model: str = "m", **extra: Any) -> Entry:
    return cast(Entry, {"protocol": protocol, "base_url": base_url, "model": model, "api_key": "k", **extra})


def sse(*events: Event) -> Callable[..., Iterator[Event]]:
    """A stand-in for models._sdk_events that streams events."""
    def fake(entry: Entry, body: dict[str, Any]) -> Iterator[Event]:
        yield from events
    return fake


type Reading = list[Event | Exception] | Exception


class Sent:
    """An event as the SDKs yield it."""

    def __init__(self, data: Event) -> None:
        self.data = data

    def to_dict(self) -> Event:
        return self.data


class Interactions:
    """A stand-in for the Interactions client. Each call to create or get consumes the next scripted stream: either an
    exception raised on opening, or a list of events, with any exception among them raised when reached."""

    def __init__(self, *readings: Reading) -> None:
        self.readings = list(readings)
        self.creates = 0
        self.gets: list[tuple[str, str | None]] = []

    def create(self, **body: Any) -> Iterator[Sent]:
        self.creates += 1
        return self._open()

    def get(self, interaction_id: str, *, stream: bool, last_event_id: str | None = None) -> Iterator[Sent]:
        self.gets.append((interaction_id, last_event_id))
        return self._open()

    def _open(self) -> Iterator[Sent]:
        reading = self.readings.pop(0)
        if isinstance(reading, Exception):
            raise reading
        return self._stream(reading)

    @staticmethod
    def _stream(reading: list[Event | Exception]) -> Iterator[Sent]:
        for item in reading:
            if isinstance(item, Exception):
                raise item
            yield Sent(item)


def google(interactions: Interactions) -> Any:
    return mock.patch.object(models, "_sdk", return_value=SimpleNamespace(interactions=interactions))


def read(protocol: WireProtocol, *events: Event) -> Reply:
    if protocol == "gemini-interactions":
        with google(Interactions(list(events))):
            return models.stream(entry(protocol), {})
    with mock.patch.object(models, "_sdk_events", sse(*events)):
        return models.stream(entry(protocol), {})


def user(text: str, system: str = "") -> Turn:
    return models.user_turn([(text, False)], system)


def answer(protocol: WireProtocol, text: str, base_url: str = BASE, model: str = "m", **extra: Any) -> Turn:
    return cast(Turn, {"role": "assistant", "text": text, "origin": {"protocol": protocol, "base_url": base_url, "model": model}, **extra})


ENDINGS: dict[WireProtocol, Event] = {
    "openai-responses": {"type": "response.completed", "response": {"usage": {}}},
    "gemini-interactions": {"event_type": "interaction.completed", "interaction": {"status": "completed", "usage": {}}},
    "anthropic": {"type": "message_stop"},
}


class StatusError(models.anthropic.AnthropicError):
    """An SDK error for an HTTP status, as the SDKs raise it."""

    def __init__(self, status_code: int, message: str = "Insufficient user balance.") -> None:
        super().__init__(message)
        self.status_code = status_code


class StreamTest(unittest.TestCase):
    def test_a_stream_that_stops_before_its_closing_event_or_brings_no_text_is_a_failed_exchange(self) -> None:
        for protocol in ENDINGS:
            for events in [(), (ENDINGS[protocol],)]:
                with self.assertRaises(models.Retryable):
                    read(protocol, *events)

    def test_an_answer_stopped_at_the_output_limit_is_reported_and_not_returned(self) -> None:
        limits: dict[WireProtocol, list[Event]] = {
            "openai-responses": [{"type": "response.incomplete", "response": {"incomplete_details": {"reason": "max_output_tokens"}}}],
            "gemini-interactions": [{"event_type": "interaction.completed", "interaction": {"status": "incomplete"}}],
            "anthropic": [{"type": "message_delta", "delta": {"stop_reason": "max_tokens"}}, {"type": "message_stop"}],
        }
        for protocol, events in limits.items():
            with self.assertRaises(models.Truncated):
                read(protocol, *events)

    def test_a_background_interaction_is_read_on_from_the_last_event_received_after_each_cut_or_silence(self) -> None:
        def text(piece: str, mark: str) -> Event:
            return {"event_type": "step.delta", "index": 1, "delta": {"type": "text", "text": piece}, "event_id": mark}
        created: Event = {"event_type": "interaction.created", "interaction": {"id": "ix"}}
        # Google omits event_id on some events, such as a step's start, and replays them on resuming.
        search: Event = {"event_type": "step.start", "index": 2, "step": {"type": "google_search_call"}}
        stop: Event = {"event_type": "step.stop", "index": 2}
        end: Event = {"event_type": "interaction.completed", "interaction": {"status": "completed", "usage": {}}, "event_id": "e9"}
        interactions = Interactions(
            [created, text("甲", "e1"), search, models.GeminiNextGenAPIClientError("peer closed connection")],
            [search, text("乙", "e2"), models.httpx2.ReadTimeout("timed out")],
            [stop, models.GeminiNextGenAPIClientError("peer closed connection")],
            [],
            # If a resumed stream sends a different event instead of replaying one without an event_id, it is not skipped.
            [text("丙", "e3"), end])
        started: list[str] = []
        with google(interactions) as sdk, mock.patch.object(models.time, "sleep") as sleep:
            reply = models.stream(entry("gemini-interactions"), {}, on_start=started.append)
        self.assertEqual((reply.text, reply.searches, started), ("甲乙丙", 1, ["ix"]))
        self.assertEqual((interactions.creates, interactions.gets), (1, [("ix", "e1"), ("ix", "e2"), ("ix", "e2"), ("ix", "e2")]))
        self.assertEqual([c.args for c in sleep.call_args_list], [(models.BACKOFF[0],)])
        self.assertEqual(sdk.call_args.args[1], models.INTERACTION_IDLE)

    def test_connections_that_bring_no_new_event_stop_the_reading_without_creating_the_interaction_again(self) -> None:
        refused = models.GeminiNextGenAPIClientError("connection refused")
        interactions = Interactions([{"event_type": "interaction.created", "interaction": {"id": "ix"}}, refused],
                                    *[refused] * (len(models.BACKOFF) + 1))
        with google(interactions), mock.patch.object(models.time, "sleep") as sleep, self.assertRaisesRegex(RuntimeError, "Interaction ix"):
            models.send(entry("gemini-interactions"), Conversation("", [user("q")]), None)
        self.assertEqual((interactions.creates, len(interactions.gets)), (1, len(models.BACKOFF) + 1))
        self.assertEqual([c.args[0] for c in sleep.call_args_list], list(models.BACKOFF))

    def test_an_sdk_error_with_a_status_the_relay_may_not_return_again_is_retryable_and_others_are_not(self) -> None:
        for code, kind in [(502, models.Retryable), (403, RuntimeError)]:
            def failing(entry: Entry, body: dict[str, Any], code: int = code) -> Iterator[Event]:
                raise StatusError(code)
            with mock.patch.object(models, "_sdk_events", failing), self.assertRaisesRegex(kind, "Insufficient"):
                models.stream(entry("anthropic"), {})

    def test_a_token_request_whose_connection_failed_is_retryable(self) -> None:
        with google(Interactions(models.TransportError("EOF occurred in violation of protocol"))), self.assertRaisesRegex(models.Retryable, "TransportError: EOF"):
            models.stream(entry("gemini-interactions"), {})

    def test_a_relay_that_hands_web_search_back_to_the_client_is_reported(self) -> None:
        with self.assertRaisesRegex(RuntimeError, '"search": false'):
            read("anthropic", {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "name": "web_search", "id": "t"}},
                 {"type": "message_delta", "delta": {"stop_reason": "tool_use"}}, {"type": "message_stop"})

    def test_each_provider_s_readable_thinking_is_kept_with_the_answer(self) -> None:
        claude = read("anthropic", {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
                      {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "想"}},
                      {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "答"}}, {"type": "message_stop"})
        gpt = read("openai-responses", {"type": "response.reasoning_summary_text.delta", "output_index": 0, "summary_index": 0, "delta": "想"},
                   {"type": "response.output_text.delta", "output_index": 1, "content_index": 0, "delta": "答"}, ENDINGS["openai-responses"])
        gemini = read("gemini-interactions", {"event_type": "step.delta", "index": 0, "delta": {"type": "thought_summary", "content": {"type": "text", "text": "想"}}},
                      {"event_type": "step.delta", "index": 1, "delta": {"type": "text", "text": "答"}}, ENDINGS["gemini-interactions"])
        self.assertEqual([(r.thinking, r.text) for r in (claude, gpt, gemini)], [("想", "答")] * 3)


class CitationTest(unittest.TestCase):
    def test_google_gives_byte_offsets_within_each_step(self) -> None:
        reply = read("gemini-interactions",
                     {"event_type": "step.delta", "index": 0, "delta": {"type": "text", "text": "甲乙。丙丁。"}},
                     {"event_type": "step.delta", "index": 0, "delta": {"type": "text_annotation_delta", "annotations": [
                         {"type": "url_citation", "url": "https://a.example/", "title": "a", "end_index": 9}]}},
                     ENDINGS["gemini-interactions"])
        self.assertEqual((reply.text, reply.citations), ("甲乙。丙丁。", (Citation(3, "https://a.example/", "a"),)))

    def test_openai_gives_character_offsets_within_each_message(self) -> None:
        reply = read("openai-responses",
                     {"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": "先搜索。"},
                     {"type": "response.output_item.added", "output_index": 1, "item": {"type": "web_search_call"}},
                     {"type": "response.output_text.delta", "output_index": 2, "content_index": 0, "delta": "答案是三。"},
                     {"type": "response.output_text.annotation.added", "output_index": 2, "content_index": 0,
                      "annotation": {"type": "url_citation", "url": "https://b.example/", "title": "b", "end_index": 5}},
                     ENDINGS["openai-responses"])
        self.assertEqual((reply.text, reply.searches), ("先搜索。\n\n答案是三。", 1))
        self.assertEqual(reply.citations, (Citation(11, "https://b.example/", "b"),))

    def test_an_answer_that_stops_on_a_search_the_request_did_not_offer_says_so(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "联网搜索"):
            read("gemini-interactions",
                 {"event_type": "step.start", "index": 0, "step": {"type": "thought"}},
                 {"event_type": "step.start", "index": 1, "step": {"type": "google_search_call", "arguments": {}}},
                 ENDINGS["gemini-interactions"])

    def test_anthropic_cites_the_whole_text_block(self) -> None:
        reply = read("anthropic",
                     {"type": "content_block_start", "index": 0, "content_block": {"type": "server_tool_use", "name": "web_search"}},
                     {"type": "content_block_delta", "index": 2, "delta": {"type": "text_delta", "text": "据官网，"}},
                     {"type": "content_block_delta", "index": 3, "delta": {"type": "citations_delta", "citation": {"url": "https://c.example/", "title": "c"}}},
                     {"type": "content_block_delta", "index": 3, "delta": {"type": "text_delta", "text": "版本是 3.15。"}},
                     {"type": "message_stop"})
        self.assertEqual((reply.text, reply.searches), ("据官网，版本是 3.15。", 1))
        self.assertEqual(reply.citations, (Citation(13, "https://c.example/", "c"),))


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

        with mock.patch.object(models, "stream", fake):
            return models.send(target, conv, None), bodies

    def test_claude_strips_signatures_into_unsigned_thinking_blocks_and_drops_them_if_rejected_again(self) -> None:
        conv = Conversation("", [user("q1"), answer("anthropic", "a1", raw=SIGNED, thinking="想"), user("q2"),
                                 answer("anthropic", "a2", raw=SIGNED, thinking="想"), user("q3")])
        reply, bodies = self.send(conv, entry("anthropic"), models._Unverified("bad", 3), models._Unverified("bad", 1),
                                  models._Unverified("bad", 1), Reply("ok", {}))
        self.assertEqual((reply.text, len(bodies)), ("ok", 4))
        self.assertEqual(bodies[1]["messages"][1]["content"], SIGNED)
        self.assertEqual(bodies[1]["messages"][3]["content"], [{"type": "thinking", "thinking": "想"}, {"type": "text", "text": "a2"}])
        self.assertEqual(bodies[2]["messages"][1]["content"], [{"type": "thinking", "thinking": "想"}, {"type": "text", "text": "a1"}])
        self.assertEqual(bodies[3]["messages"][1]["content"], [{"type": "text", "text": "a1"}])
        self.assertEqual(bodies[3]["messages"][3]["content"], [{"type": "text", "text": "a2"}])
        self.assertEqual([(t.get("as_text"), t.get("drop_thinking")) for t in conv.turns if t["role"] == "assistant"], [(True, True), (True, True)])
        with self.assertRaises(RuntimeError):
            self.send(conv, entry("anthropic"), models._Unverified("bad", 1))

    def test_with_an_added_instruction_every_claude_answer_goes_as_text(self) -> None:
        conv = Conversation("", [user("q1"), answer("anthropic", "a1", raw=SIGNED), user("q2", system="追加"), answer("anthropic", "a2", raw=SIGNED), user("q3")])
        self.send(conv, entry("anthropic"), models._Unverified("bad", 3), Reply("ok", {}))
        self.assertEqual([t.get("as_text") for t in conv.turns if t["role"] == "assistant"], [True, True])

    def test_gpt_sends_only_the_answer_holding_the_named_item_as_text(self) -> None:
        def items(n: int) -> list[dict[str, Any]]:
            return [{"type": "reasoning", "id": f"rs_{n}", "encrypted_content": "E"}]
        conv = Conversation("", [user("q1"), answer("openai-responses", "a1", raw=items(1)), user("q2"), answer("openai-responses", "a2", raw=items(2)), user("q3")])
        self.send(conv, entry("openai-responses"), models._Unverified("bad", "rs_2"), Reply("ok", {}))
        self.assertEqual([t.get("as_text") for t in conv.turns if t["role"] == "assistant"], [None, True])

    def test_gemini_rebuilds_the_conversation_once_for_a_gone_interaction_or_an_unreadable_signature(self) -> None:
        for error in (models._Gone("404"), models._Unverified("thought signature", None)):
            conv = Conversation("", [user("q1"), answer("gemini-interactions", "g1", interaction_id="i1"), user("q2")])
            _, bodies = self.send(conv, entry("gemini-interactions"), error, Reply("ok", {}))
            self.assertEqual(("previous_interaction_id" in bodies[0], "previous_interaction_id" in bodies[1]), (True, False))
        with self.assertRaises(RuntimeError):
            self.send(Conversation("", [user("q1")]), entry("gemini-interactions"), models._Gone("404 model not found"))

    def test_the_400s_that_say_a_handed_back_part_cannot_be_verified_name_the_part(self) -> None:
        class OpenAIBad(models.openai.OpenAIError):
            status_code, code = 400, "invalid_encrypted_content"

        class GoogleBad(models.GeminiNextGenAPIClientError):
            status_code = 400

        claude = models._failure(StatusError(400, "messages.3.content.0: Invalid `signature` in `thinking` block"))
        gpt = models._failure(OpenAIBad("The encrypted content for item rs_abc could not be verified."))
        gemini = models._failure(GoogleBad("Corrupted thought signature."))
        self.assertEqual([getattr(e, "where", "-") for e in (claude, gpt, gemini)], [3, "rs_abc", None])
        self.assertNotIsInstance(models._failure(StatusError(400, "messages.1: something else")), models._Unverified)


class PartTest(unittest.TestCase):
    def test_a_file_of_utf8_text_goes_as_text_and_others_in_the_part_each_api_defines(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            note, image = Path(d, "n.md"), Path(d, "p.png")
            note.write_text("文字", encoding="utf-8")
            image.write_bytes(b"\x89PNG\r\n\x1a\n\x00\xff")
            kinds = {protocol: models.part(models.Media.of(image), protocol)["type"] for protocol in ENDINGS}
            texts = {models.part(models.Media.of(note), protocol)["text"] for protocol in ENDINGS}
        self.assertEqual(kinds, {"openai-responses": "input_image", "gemini-interactions": "image", "anthropic": "image"})
        self.assertEqual(texts, {"文字"})

    def test_a_file_of_utf8_text_goes_as_text_whatever_its_extension(self) -> None:
        # .diff gives no MIME type, and on Windows .ts gives a video type.
        with tempfile.TemporaryDirectory() as d:
            files = [Path(d, name) for name in ("c.diff", "s.ts")]
            for file in files:
                file.write_text("+ 改动", encoding="utf-8")
            texts = {models.part(models.Media.of(file), protocol)["text"] for file in files for protocol in ENDINGS}
        self.assertEqual(texts, {"+ 改动"})


if __name__ == "__main__":
    unittest.main()
