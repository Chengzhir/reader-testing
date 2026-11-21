# These tests check how streams reads answers and classifies errors, which it does in private functions and classes.
# pyright: reportPrivateUsage=false
import unittest
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

from reader_testing import conversation, dispatch, replies
from reader_testing.backends import streams
from reader_testing.conversation import Conversation, Turn
from reader_testing.endpoints import Entry, WireProtocol
from reader_testing.replies import Citation, Event, Reply

BASE = "http://x/v1"


def entry(
    protocol: WireProtocol, base_url: str = BASE, model: str = "m", **extra: Any
) -> Entry:
    return cast(
        Entry,
        {
            "protocol": protocol,
            "base_url": base_url,
            "model": model,
            "api_key": "k",
            **extra,
        },
    )


def sse(*events: Event) -> Callable[..., Iterator[Event]]:
    """A stand-in for streams._sdk_events that streams events."""

    def fake(entry: Entry, body: dict[str, Any], client: Any = None) -> Iterator[Event]:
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
    exception raised on opening, or a list of events, with any exception among them raised when reached.
    """

    def __init__(self, *readings: Reading) -> None:
        self.readings = list(readings)
        self.creates = 0
        self.gets: list[tuple[str, str | None]] = []

    def create(self, **body: Any) -> Iterator[Sent]:
        self.creates += 1
        return self._open()

    def get(
        self, interaction_id: str, *, stream: bool, last_event_id: str | None = None
    ) -> Iterator[Sent]:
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
    return mock.patch.object(
        streams, "_sdk", return_value=SimpleNamespace(interactions=interactions)
    )


def read(protocol: WireProtocol, *events: Event) -> Reply:
    if protocol == "gemini-interactions":
        with google(Interactions(list(events))):
            return streams.stream(entry(protocol), {})
    with mock.patch.object(streams, "_sdk_events", sse(*events)):
        return streams.stream(entry(protocol), {})


def user(text: str) -> Turn:
    return conversation.user_turn([(text, False)])


ENDINGS: dict[WireProtocol, Event] = {
    "openai-responses": {"type": "response.completed", "response": {"usage": {}}},
    "gemini-interactions": {
        "event_type": "interaction.completed",
        "interaction": {"status": "completed", "usage": {}},
    },
    "anthropic": {"type": "message_stop"},
}


class StatusError(streams.anthropic.AnthropicError):
    """An SDK error for an HTTP status, as the SDKs raise it."""

    def __init__(
        self, status_code: int, message: str = "Insufficient user balance."
    ) -> None:
        super().__init__(message)
        self.status_code = status_code


class StreamTest(unittest.TestCase):
    def test_a_stream_that_stops_before_its_closing_event_or_brings_no_text_is_a_failed_exchange(
        self,
    ) -> None:
        for protocol in ENDINGS:
            for events in [(), (ENDINGS[protocol],)]:
                with self.assertRaises(replies.Retryable):
                    read(protocol, *events)

    def test_an_answer_stopped_at_the_output_limit_is_reported_and_not_returned(
        self,
    ) -> None:
        limits: dict[WireProtocol, list[Event]] = {
            "openai-responses": [
                {
                    "type": "response.incomplete",
                    "response": {"incomplete_details": {"reason": "max_output_tokens"}},
                }
            ],
            "gemini-interactions": [
                {
                    "event_type": "interaction.completed",
                    "interaction": {"status": "incomplete"},
                }
            ],
            "anthropic": [
                {"type": "message_delta", "delta": {"stop_reason": "max_tokens"}},
                {"type": "message_stop"},
            ],
        }
        for protocol, events in limits.items():
            with self.assertRaises(replies.Truncated):
                read(protocol, *events)

    def test_a_background_interaction_is_read_on_from_the_last_event_received_after_each_cut_or_silence(
        self,
    ) -> None:
        def text(piece: str, mark: str) -> Event:
            return {
                "event_type": "step.delta",
                "index": 1,
                "delta": {"type": "text", "text": piece},
                "event_id": mark,
            }

        created: Event = {
            "event_type": "interaction.created",
            "interaction": {"id": "ix"},
        }
        # Google omits event_id on some events, such as a step's start, and replays them on resuming.
        search: Event = {
            "event_type": "step.start",
            "index": 2,
            "step": {"type": "google_search_call"},
        }
        stop: Event = {"event_type": "step.stop", "index": 2}
        end: Event = {
            "event_type": "interaction.completed",
            "interaction": {"status": "completed", "usage": {}},
            "event_id": "e9",
        }
        interactions = Interactions(
            [
                created,
                text("甲", "e1"),
                search,
                streams.GeminiNextGenAPIClientError("peer closed connection"),
            ],
            [search, text("乙", "e2"), streams.httpx2.ReadTimeout("timed out")],
            [stop, streams.GeminiNextGenAPIClientError("peer closed connection")],
            [],
            # If a resumed stream sends a different event instead of replaying one without an event_id, it is not skipped.
            [text("丙", "e3"), end],
        )
        started: list[str] = []
        with (
            google(interactions),
            mock.patch.object(streams.time, "sleep") as sleep,
        ):
            reply = streams.stream(
                entry("gemini-interactions"), {}, on_start=started.append
            )
        self.assertEqual(
            (reply.text, reply.searches, started), ("甲乙丙", 1, ["interaction ix"])
        )
        self.assertEqual(
            (interactions.creates, interactions.gets),
            (1, [("ix", "e1"), ("ix", "e2"), ("ix", "e2"), ("ix", "e2")]),
        )
        self.assertEqual(
            [c.args for c in sleep.call_args_list], [(replies.BACKOFF[0],)]
        )

    def test_connections_that_bring_no_new_event_stop_the_reading_without_creating_the_interaction_again(
        self,
    ) -> None:
        refused = streams.GeminiNextGenAPIClientError("connection refused")
        interactions = Interactions(
            [
                {"event_type": "interaction.created", "interaction": {"id": "ix"}},
                refused,
            ],
            *[refused] * (len(replies.BACKOFF) + 1),
        )
        with (
            google(interactions),
            mock.patch.object(streams.time, "sleep") as sleep,
            self.assertRaisesRegex(RuntimeError, "Interaction ix"),
        ):
            dispatch.send(
                entry("gemini-interactions"), Conversation("", [user("q")]), None
            )
        self.assertEqual(
            (interactions.creates, len(interactions.gets)),
            (1, len(replies.BACKOFF) + 1),
        )
        self.assertEqual(
            [c.args[0] for c in sleep.call_args_list], list(replies.BACKOFF)
        )

    def test_a_non_retryable_status_while_reconnecting_fails_immediately_without_triggering_gone(
        self,
    ) -> None:
        class NotFound(streams.GeminiNextGenAPIClientError):
            status_code = 404

        interactions = Interactions(
            [
                {"event_type": "interaction.created", "interaction": {"id": "ix"}},
                streams.httpx2.ReadTimeout("timed out"),
            ],
            NotFound("interaction vanished"),
        )
        with (
            google(interactions),
            mock.patch.object(streams.time, "sleep") as sleep,
            self.assertRaisesRegex(RuntimeError, "Interaction ix") as caught,
        ):
            streams.stream(
                entry("gemini-interactions"), {"previous_interaction_id": "prev"}
            )
        self.assertNotIsInstance(caught.exception, replies.Gone)
        self.assertEqual((len(interactions.gets), sleep.call_count), (1, 0))

    def test_a_missing_credentials_file_fails_immediately_without_being_retried(
        self,
    ) -> None:
        missing = entry(
            "gemini-interactions",
            base_url="https://aiplatform.googleapis.com/v1beta1/projects/p/locations/global",
            api_key="",
            credentials_file="/nonexistent/reader-testing-missing-adc.json",
        )
        with self.assertRaises(FileNotFoundError):
            streams.stream(missing, {})

    def test_an_sdk_error_with_a_status_the_relay_may_not_return_again_is_retryable_and_others_are_not(
        self,
    ) -> None:
        for code, kind in [(502, replies.Retryable), (403, RuntimeError)]:

            def failing(
                entry: Entry,
                body: dict[str, Any],
                client: Any = None,
                code: int = code,
            ) -> Iterator[Event]:
                raise StatusError(code)

            with (
                mock.patch.object(streams, "_sdk_events", failing),
                self.assertRaisesRegex(kind, "Insufficient"),
            ):
                streams.stream(entry("anthropic"), {})

    def test_a_gpt_refusal_is_an_error_that_is_not_sent_again(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "拒绝回答：不能") as caught:
            read(
                "openai-responses",
                {
                    "type": "response.refusal.delta",
                    "output_index": 0,
                    "content_index": 0,
                    "delta": "不能",
                },
                ENDINGS["openai-responses"],
            )
        self.assertNotIsInstance(caught.exception, replies.Retryable)

    def test_a_404_is_a_gone_interaction_only_when_the_request_went_on_from_one(
        self,
    ) -> None:
        class NotFound(streams.GeminiNextGenAPIClientError):
            status_code = 404

        for body, kind in (
            ({"previous_interaction_id": "i1"}, replies.Gone),
            ({}, RuntimeError),
        ):
            with google(Interactions(NotFound("not found"))), self.assertRaises(kind):
                streams.stream(entry("gemini-interactions"), body)

    def test_a_token_request_whose_connection_failed_is_retryable(self) -> None:
        with (
            google(
                Interactions(
                    streams.TransportError("EOF occurred in violation of protocol")
                )
            ),
            self.assertRaisesRegex(replies.Retryable, "TransportError: EOF"),
        ):
            streams.stream(entry("gemini-interactions"), {})

    def test_a_relay_that_hands_web_search_back_to_the_client_is_reported(self) -> None:
        with self.assertRaisesRegex(RuntimeError, '"search": false'):
            read(
                "anthropic",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {
                        "type": "tool_use",
                        "name": "web_search",
                        "id": "t",
                    },
                },
                {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
                {"type": "message_stop"},
            )

    def test_each_provider_s_readable_thinking_is_kept_with_the_answer(self) -> None:
        claude = read(
            "anthropic",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "thinking", "thinking": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "thinking_delta", "thinking": "想"},
            },
            {
                "type": "content_block_delta",
                "index": 1,
                "delta": {"type": "text_delta", "text": "答"},
            },
            {"type": "message_stop"},
        )
        gpt = read(
            "openai-responses",
            {
                "type": "response.reasoning_summary_text.delta",
                "output_index": 0,
                "summary_index": 0,
                "delta": "想",
            },
            {
                "type": "response.output_text.delta",
                "output_index": 1,
                "content_index": 0,
                "delta": "答",
            },
            ENDINGS["openai-responses"],
        )
        gemini = read(
            "gemini-interactions",
            {
                "event_type": "step.delta",
                "index": 0,
                "delta": {
                    "type": "thought_summary",
                    "content": {"type": "text", "text": "想"},
                },
            },
            {
                "event_type": "step.delta",
                "index": 1,
                "delta": {"type": "text", "text": "答"},
            },
            ENDINGS["gemini-interactions"],
        )
        self.assertEqual(
            [(r.thinking, r.text) for r in (claude, gpt, gemini)], [("想", "答")] * 3
        )

    def test_the_400s_that_say_a_handed_back_part_cannot_be_verified_name_the_part(
        self,
    ) -> None:
        class OpenAIBad(streams.openai.OpenAIError):
            status_code, code = 400, "invalid_encrypted_content"

        class GoogleBad(streams.GeminiNextGenAPIClientError):
            status_code = 400

        def fail_with(protocol: WireProtocol, exc: Exception) -> Exception:
            if protocol == "gemini-interactions":
                with google(Interactions(exc)):
                    with self.assertRaises(Exception) as caught:
                        streams.stream(entry(protocol), {})
                    return caught.exception

            def failing(
                e: Entry, body: dict[str, Any], client: Any = None
            ) -> Iterator[Event]:
                raise exc

            with mock.patch.object(streams, "_sdk_events", failing):
                with self.assertRaises(Exception) as caught:
                    streams.stream(entry(protocol), {})
                return caught.exception

        claude = fail_with(
            "anthropic",
            StatusError(
                400, "messages.3.content.0: Invalid `signature` in `thinking` block"
            ),
        )
        gpt = fail_with(
            "openai-responses",
            OpenAIBad("The encrypted content for item rs_abc could not be verified."),
        )
        gemini = fail_with(
            "gemini-interactions", GoogleBad("Corrupted thought signature.")
        )
        for err, expected in ((claude, 3), (gpt, "rs_abc"), (gemini, None)):
            self.assertIsInstance(err, replies.Unverified)
            assert isinstance(err, replies.Unverified)
            self.assertEqual(err.where, expected)
        other = fail_with("anthropic", StatusError(400, "messages.1: something else"))
        self.assertNotIsInstance(other, replies.Unverified)


class CitationTest(unittest.TestCase):
    def test_google_gives_byte_offsets_within_each_step(self) -> None:
        reply = read(
            "gemini-interactions",
            {
                "event_type": "step.delta",
                "index": 0,
                "delta": {"type": "text", "text": "甲乙。丙丁。"},
            },
            {
                "event_type": "step.delta",
                "index": 0,
                "delta": {
                    "type": "text_annotation_delta",
                    "annotations": [
                        {
                            "type": "url_citation",
                            "url": "https://a.example/",
                            "title": "a",
                            "end_index": 9,
                        }
                    ],
                },
            },
            ENDINGS["gemini-interactions"],
        )
        self.assertEqual(
            (reply.text, reply.citations),
            ("甲乙。丙丁。", (Citation(3, "https://a.example/", "a"),)),
        )

    def test_openai_gives_character_offsets_within_each_message(self) -> None:
        reply = read(
            "openai-responses",
            {
                "type": "response.output_text.delta",
                "output_index": 0,
                "content_index": 0,
                "delta": "先搜索。",
            },
            {
                "type": "response.output_item.added",
                "output_index": 1,
                "item": {"type": "web_search_call"},
            },
            {
                "type": "response.output_text.delta",
                "output_index": 2,
                "content_index": 0,
                "delta": "答案是三。",
            },
            {
                "type": "response.output_text.annotation.added",
                "output_index": 2,
                "content_index": 0,
                "annotation": {
                    "type": "url_citation",
                    "url": "https://b.example/",
                    "title": "b",
                    "end_index": 5,
                },
            },
            ENDINGS["openai-responses"],
        )
        self.assertEqual((reply.text, reply.searches), ("先搜索。\n\n答案是三。", 1))
        self.assertEqual(reply.citations, (Citation(11, "https://b.example/", "b"),))

    def test_an_answer_that_stops_on_a_search_the_request_did_not_offer_says_so(
        self,
    ) -> None:
        with self.assertRaisesRegex(RuntimeError, "联网搜索"):
            read(
                "gemini-interactions",
                {"event_type": "step.start", "index": 0, "step": {"type": "thought"}},
                {
                    "event_type": "step.start",
                    "index": 1,
                    "step": {"type": "google_search_call", "arguments": {}},
                },
                ENDINGS["gemini-interactions"],
            )

    def test_anthropic_cites_the_whole_text_block(self) -> None:
        reply = read(
            "anthropic",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "server_tool_use", "name": "web_search"},
            },
            {
                "type": "content_block_delta",
                "index": 2,
                "delta": {"type": "text_delta", "text": "据官网，"},
            },
            {
                "type": "content_block_delta",
                "index": 3,
                "delta": {
                    "type": "citations_delta",
                    "citation": {"url": "https://c.example/", "title": "c"},
                },
            },
            {
                "type": "content_block_delta",
                "index": 3,
                "delta": {"type": "text_delta", "text": "版本是 3.15。"},
            },
            {"type": "message_stop"},
        )
        self.assertEqual((reply.text, reply.searches), ("据官网，版本是 3.15。", 1))
        self.assertEqual(reply.citations, (Citation(13, "https://c.example/", "c"),))


class GoogleClientTest(unittest.TestCase):
    def test_an_agent_platform_url_gives_a_vertex_client_and_an_ai_studio_url_a_keyed_one(
        self,
    ) -> None:
        done: list[Event | Exception] = [
            {
                "event_type": "step.delta",
                "index": 0,
                "delta": {"type": "text", "text": "答"},
            },
            ENDINGS["gemini-interactions"],
        ]

        def make_client(**_: Any) -> SimpleNamespace:
            return SimpleNamespace(interactions=Interactions(list(done)))

        streams._client.cache_clear()
        with (
            mock.patch.object(
                streams.genai,
                "Client",
                side_effect=make_client,
            ) as made,
            mock.patch.object(
                streams.Credentials, "from_authorized_user_file", return_value="creds"
            ),
        ):
            streams.stream(
                entry(
                    "gemini-interactions",
                    base_url="https://aiplatform.googleapis.com/v1/projects/p/locations/global",
                    api_key="",
                    credentials_file="adc.json",
                ),
                {},
            )
            streams.stream(
                entry(
                    "gemini-interactions",
                    base_url="https://generativelanguage.googleapis.com/v1beta",
                    api_key="k",
                ),
                {},
            )
        streams._client.cache_clear()
        vertex, keyed = made.call_args_list
        self.assertEqual(
            (
                vertex.kwargs["project"],
                vertex.kwargs["location"],
                vertex.kwargs["credentials"],
            ),
            ("p", "global", "creds"),
        )
        options = keyed.kwargs["http_options"]
        self.assertEqual(
            (keyed.kwargs["api_key"], options.base_url, options.api_version),
            ("k", "https://generativelanguage.googleapis.com", "v1beta"),
        )
        self.assertEqual(vertex.kwargs["http_options"].retry_options.attempts, 1)
        self.assertEqual(
            vertex.kwargs["http_options"].timeout, streams.INTERACTION_IDLE * 1000
        )


if __name__ == "__main__":
    unittest.main()
