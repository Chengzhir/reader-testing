import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, cast
from unittest import mock

from reader_testing import conversation, dispatch, replies, schema
from reader_testing.backends import agy, claude_cli, streams, wire
from reader_testing.conversation import Conversation, Media, Turn
from reader_testing.endpoints import ApiProtocol, Entry, WireProtocol
from reader_testing.replies import Reply

BASE = "http://x/v1"
PROTOCOLS: tuple[ApiProtocol, ...] = (
    "openai-responses",
    "gemini-interactions",
    "anthropic",
)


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


def user(text: str) -> Turn:
    return conversation.user_turn([(text, False)])


def answer(
    protocol: WireProtocol,
    text: str,
    base_url: str = BASE,
    model: str = "m",
    **extra: Any,
) -> Turn:
    return cast(
        Turn,
        {
            "role": "assistant",
            "text": text,
            "origin": {"protocol": protocol, "base_url": base_url, "model": model},
            **extra,
        },
    )


SIGNED = [
    {"type": "thinking", "thinking": "想", "signature": "SIG"},
    {"type": "text", "text": "答"},
]


class ReplayTest(unittest.TestCase):
    def test_claude_gets_its_endpoint_s_output_back_and_other_endpoints_thinking_as_unsigned_thinking_blocks(
        self,
    ) -> None:
        unsigned = [
            {"type": "thinking", "thinking": "旧想"},
            {"type": "text", "text": "无签名"},
        ]
        conv = Conversation(
            "规则",
            [
                user("q1"),
                answer("anthropic", "答", model="m1", raw=SIGNED),
                user("q2"),
                answer(
                    "openai-responses", "外答", base_url="http://y/v1", thinking="外想"
                ),
                user("q3"),
                answer("anthropic", "无签名", raw=unsigned, thinking="旧想"),
                user("q4"),
            ],
        )
        body = wire.body(entry("anthropic", model="m2"), conv, "high", search=False)
        messages = body["messages"]
        self.assertEqual(messages[1]["content"], SIGNED)
        self.assertEqual(
            messages[3]["content"],
            [
                {"type": "thinking", "thinking": "外想"},
                {"type": "text", "text": "外答"},
            ],
        )
        self.assertEqual(messages[5]["content"], unsigned)
        self.assertEqual(messages[-1]["role"], "user")
        self.assertEqual(
            (body["system"], body["thinking"]),
            ("规则", {"type": "adaptive", "display": "summarized"}),
        )

    def test_gpt_gets_every_output_item_of_its_endpoint_back_and_one_instruction(
        self,
    ) -> None:
        items = [
            {"type": "reasoning", "id": "rs_1", "encrypted_content": "E"},
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "答"}],
            },
        ]
        conv = Conversation(
            "规则",
            [
                user("q1"),
                answer("openai-responses", "答", model="old", raw=items),
                user("q2"),
                answer("anthropic", "克答", thinking="克想"),
                user("q3"),
            ],
        )
        body = wire.body(entry("openai-responses"), conv, None, search=True)
        self.assertEqual(body["input"][1:3], items)
        self.assertEqual(
            body["input"][4]["content"],
            [{"type": "output_text", "text": "<thinking>\n克想\n</thinking>\n\n克答"}],
        )
        self.assertEqual(
            (body["instructions"], body["reasoning"]),
            ("规则", {"summary": "auto"}),
        )

    def test_gemini_goes_on_from_its_endpoint_s_latest_interaction_with_later_turns_as_steps(
        self,
    ) -> None:
        conv = Conversation(
            "规则",
            [
                user("q1"),
                answer("gemini-interactions", "g1", interaction_id="i1"),
                user("q2"),
                answer("anthropic", "c2", thinking="c想"),
                user("q3"),
            ],
        )
        body = wire.body(
            entry("gemini-interactions", model="argon"), conv, "high", search=True
        )
        self.assertEqual(body["previous_interaction_id"], "i1")
        self.assertEqual(
            [s["type"] for s in body["input"]],
            ["user_input", "thought", "model_output", "user_input"],
        )
        self.assertEqual(
            body["input"][1],
            {"type": "thought", "summary": [{"type": "text", "text": "c想"}]},
        )
        self.assertEqual(
            (body["system_instruction"], body["tools"]),
            ("规则", [{"type": "google_search"}, {"type": "url_context"}]),
        )

    def test_search_tools_go_with_a_searching_turn_and_claude_keeps_them_with_search_turned_off(
        self,
    ) -> None:
        conv = Conversation("", [user("q")])
        claude_on, claude_off = (
            wire.body(entry("anthropic"), conv, None, search=s) for s in (True, False)
        )
        self.assertEqual(
            (claude_on["tools"], claude_off["tool_choice"]),
            (claude_off["tools"], {"type": "none"}),
        )
        for protocol in ("openai-responses", "gemini-interactions"):
            on, off = (
                wire.body(entry(protocol), conv, None, search=s) for s in (True, False)
            )
            self.assertEqual(on["tools"], wire.search_tools(protocol))
            self.assertFalse(
                {"tools", "tool_choice"} & set(off)
                or "tool_choice" in off.get("generation_config", {})
            )
        self.assertNotIn(
            "tools",
            wire.body(entry("anthropic", search=False), conv, None, search=True),
        )
        self.assertNotIn(
            "thinking", wire.body(entry("anthropic"), conv, None, search=False)
        )

    def test_a_schema_goes_where_each_api_takes_it(self) -> None:
        conv, schema_obj = Conversation("", [user("q")]), {"type": "object"}
        claude = wire.body(
            entry("anthropic"), conv, "high", search=False, schema=schema_obj
        )
        gpt = wire.body(
            entry("openai-responses"), conv, None, search=False, schema=schema_obj
        )
        gemini = wire.body(
            entry("gemini-interactions"), conv, None, search=False, schema=schema_obj
        )
        self.assertEqual(
            claude["output_config"],
            {"effort": "high", "format": {"type": "json_schema", "schema": schema_obj}},
        )
        self.assertEqual(
            gpt["text"],
            {
                "format": {
                    "type": "json_schema",
                    "name": "reply",
                    "schema": schema_obj,
                    "strict": True,
                }
            },
        )
        self.assertEqual(
            gemini["response_format"],
            {"type": "text", "mime_type": "application/json", "schema": schema_obj},
        )


class SchemaTest(unittest.TestCase):
    SCHEMA: dict[str, Any] = {
        "type": "object",
        "properties": {
            "n": {"type": "integer"},
            "r": {"type": ["string", "null"]},
            "v": {
                "anyOf": [
                    {"type": "array", "items": {"type": "string"}},
                    {"type": "boolean"},
                ]
            },
        },
        "required": ["n", "r", "v"],
        "additionalProperties": False,
    }

    def test_a_value_is_checked_for_type_required_and_extra_properties_items_and_any_of(
        self,
    ) -> None:
        self.assertIsNone(schema.mismatch({"n": 1, "r": None, "v": ["a"]}, self.SCHEMA))
        for wrong in (
            {"n": True, "r": None, "v": True},
            {"n": 1, "v": True},
            {"n": 1, "r": "", "v": True, "x": 0},
            {"n": 1, "r": "", "v": [1]},
        ):
            self.assertIsNotNone(schema.mismatch(wrong, self.SCHEMA), wrong)

    def test_an_answer_departing_from_the_schema_is_an_error_and_a_refusal_is_not_checked(
        self,
    ) -> None:
        conv = Conversation("", [user("q")])
        for text, error in (
            ('{"n": 1, "r": null, "v": false}', False),
            ('{"n": "1"}', True),
            ("先说两句：{}", True),
        ):
            with mock.patch.object(streams, "stream", return_value=Reply(text, ({},))):
                if error:
                    with self.assertRaisesRegex(RuntimeError, "schema"):
                        dispatch.send(
                            entry("anthropic"), conv, None, schema=self.SCHEMA
                        )
                else:
                    self.assertEqual(
                        dispatch.send(
                            entry("anthropic"), conv, None, schema=self.SCHEMA
                        ).text,
                        text,
                    )
        with mock.patch.object(
            streams, "stream", return_value=Reply("", ({},), refusal="cyber")
        ):
            self.assertEqual(
                dispatch.send(
                    entry("anthropic"), conv, None, schema=self.SCHEMA
                ).refusal,
                "cyber",
            )


class AgyTest(unittest.TestCase):
    AGY = cast(Entry, {"protocol": "antigravity-cli", "model": "gemini-4-neon"})

    def held(self, conversation: str, tools: tuple[str, ...]) -> Turn:
        return answer(
            "antigravity-cli",
            "甲答",
            base_url="",
            raw=[{"conversation_id": conversation, "tools": list(tools)}],
        )

    @staticmethod
    def text(request: agy.Request) -> str:
        return "".join(p for p in request.pieces if isinstance(p, str))

    def test_a_turn_goes_on_in_the_latest_conversation_with_later_turns_as_text(
        self,
    ) -> None:
        conv = Conversation(
            "规则",
            [
                user("q1"),
                self.held("c1", agy.tools(True)),
                user("q2"),
                answer("anthropic", "克答", thinking="克想"),
                user("q3"),
            ],
        )
        request = agy.request(self.AGY, conv, search=False, schema=None)
        text = self.text(request)
        self.assertEqual(
            (request.conversation, request.instruction, request.tools),
            ("c1", "", ("view_file", "search_web", "finish")),
        )
        self.assertIn("<history>", text)
        self.assertIn(
            '<turn index="1">\n<user>\nq2\n</user>\n<your_response>\n<thinking>\n克想\n</thinking>\n克答\n</your_response>\n</turn>',
            text,
        )
        self.assertNotIn("甲答", text)
        self.assertTrue(text.endswith("<current_turn>\nq3\n</current_turn>"))

    def test_a_new_conversation_includes_all_supported_tools_by_default(
        self,
    ) -> None:
        conv = Conversation(
            "规则", [user("q1"), answer("anthropic", "克答"), user("q2")]
        )
        read_req = agy.request(self.AGY, conv, search=False, schema={"type": "object"})
        self.assertEqual(
            (read_req.conversation, read_req.instruction, read_req.tools),
            (None, "规则", ("view_file", "search_web", "finish")),
        )
        chat_req = agy.request(self.AGY, conv, search=False, schema=None)
        self.assertEqual(
            (chat_req.conversation, chat_req.instruction, chat_req.tools),
            (None, "规则", ("view_file", "search_web", "finish")),
        )
        no_search_entry = cast(Entry, {**self.AGY, "search": False})
        no_search_req = agy.request(no_search_entry, conv, search=True, schema=None)
        self.assertEqual(no_search_req.tools, ("view_file", "finish"))
        self.assertIn("<history>", self.text(read_req))
        self.assertIn(
            "<user>\nq1\n</user>\n<your_response>\n克答\n</your_response>",
            self.text(read_req),
        )
        self.assertTrue(
            self.text(read_req).endswith("<current_turn>\nq2\n</current_turn>")
        )
        self.assertEqual(
            agy.request(
                self.AGY, Conversation("规则", [user("q")]), False, None
            ).pieces,
            ["q"],
        )

    def test_continuing_reuses_conversation_across_search_and_schema_and_fails_if_tool_missing(
        self,
    ) -> None:
        full_conv = Conversation(
            "规则", [user("q1"), self.held("c1", agy.tools(True)), user("q2")]
        )
        for search, schema_obj in (
            (True, None),
            (False, None),
            (False, {"type": "object"}),
            (True, {"type": "object"}),
        ):
            kept = agy.request(self.AGY, full_conv, search=search, schema=schema_obj)
            self.assertEqual(
                (kept.conversation, kept.tools),
                ("c1", ("view_file", "search_web", "finish")),
            )
        legacy_conv = Conversation(
            "规则", [user("q1"), self.held("c2", ("view_file",)), user("q2")]
        )
        with self.assertRaisesRegex(RuntimeError, "search_web"):
            agy.request(self.AGY, legacy_conv, search=True, schema=None)
        with self.assertRaisesRegex(RuntimeError, "finish"):
            agy.request(self.AGY, legacy_conv, search=False, schema={"type": "object"})

    def test_a_conversation_agy_no_longer_has_is_sent_again_as_text(self) -> None:
        conv = Conversation(
            "规则", [user("q1"), self.held("c1", agy.tools(True)), user("q2")]
        )
        requests: list[agy.Request] = []

        def fake(
            entry: Entry, request: agy.Request, effort: str | None, on_start: Any = None
        ) -> Reply:
            requests.append(request)
            if request.conversation:
                raise replies.Gone("gone")
            return Reply("答", ({},))

        with mock.patch.object(agy, "run", fake):
            self.assertEqual(dispatch.send(self.AGY, conv, None).text, "答")
        self.assertEqual(
            ([r.conversation for r in requests], conv.turns[1].get("as_text")),
            (["c1", None], True),
        )


class ClaudeCliTest(unittest.TestCase):
    LOCAL = cast(Entry, {"protocol": "claude-cli", "model": "claude-opus-5-5"})
    REMOTE = cast(
        Entry, {"protocol": "claude-cli", "ssh": "devbox", "model": "claude-opus-5-5"}
    )
    REMOTE_SONNET = cast(
        Entry, {"protocol": "claude-cli", "ssh": "devbox", "model": "claude-sonnet-5-5"}
    )

    def held(self, session: str, base_url: str) -> Turn:
        return answer(
            "claude-cli",
            "克答",
            base_url=base_url,
            raw=[{"session_id": session}],
        )

    def test_same_ssh_host_shares_sessions_while_local_and_other_hosts_do_not(
        self,
    ) -> None:
        conv = Conversation(
            "规则", [user("q1"), self.held("s1", "ssh://devbox"), user("q2")]
        )
        resumed = claude_cli.request(self.REMOTE_SONNET, conv, search=True, schema=None)
        self.assertEqual(
            (resumed.session, resumed.instruction, resumed.search), ("s1", "", True)
        )
        self.assertEqual(resumed.content, [{"type": "text", "text": "q2"}])
        fresh = claude_cli.request(self.LOCAL, conv, search=False, schema=None)
        self.assertEqual(
            (fresh.session, fresh.instruction, fresh.search), (None, "规则", False)
        )
        self.assertIn("<history>", fresh.content[0]["text"])
        self.assertIn("克答", fresh.content[0]["text"])

    def test_inline_media_uses_anthropic_blocks_and_gone_session_rebuilds_once(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as d:
            image = Path(d, "p.png")
            image.write_bytes(b"\x89PNG\r\n\x1a\n")
            conv = Conversation(
                "规则",
                [
                    user("q1"),
                    self.held("s1", "ssh://devbox"),
                    conversation.user_turn([("看图", False), (Media.of(image), False)]),
                ],
            )
            requests: list[claude_cli.Request] = []

            def fake(
                entry: Entry,
                request: claude_cli.Request,
                effort: str | None,
                on_start: Any = None,
            ) -> Reply:
                requests.append(request)
                if request.session:
                    raise replies.Gone("gone")
                return Reply("红", ({},))

            with mock.patch.object(claude_cli, "run", fake):
                self.assertEqual(dispatch.send(self.REMOTE, conv, "xhigh").text, "红")
        self.assertEqual(
            ([r.session for r in requests], conv.turns[1].get("as_text")),
            (["s1", None], True),
        )
        self.assertEqual([b["type"] for b in requests[0].content], ["text", "image"])


class AsTextTest(unittest.TestCase):
    def send(
        self, conv: Conversation, target: Entry, *outcomes: Reply | Exception
    ) -> tuple[Reply, list[dict[str, Any]]]:
        bodies: list[dict[str, Any]] = []
        queue = iter(outcomes)

        def fake(entry: Entry, body: dict[str, Any], on_start: Any = None) -> Reply:
            bodies.append(body)
            outcome = next(queue)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        with mock.patch.object(streams, "stream", fake):
            return dispatch.send(target, conv, None), bodies

    def test_claude_strips_signatures_into_unsigned_thinking_blocks_and_drops_them_if_rejected_again(
        self,
    ) -> None:
        conv = Conversation(
            "",
            [
                user("q1"),
                answer("anthropic", "a1", raw=SIGNED, thinking="想"),
                user("q2"),
                answer("anthropic", "a2", raw=SIGNED, thinking="想"),
                user("q3"),
            ],
        )
        reply, bodies = self.send(
            conv,
            entry("anthropic"),
            replies.Unverified("bad", 3),
            replies.Unverified("bad", 1),
            replies.Unverified("bad", 1),
            Reply("ok", ({},)),
        )
        self.assertEqual((reply.text, len(bodies)), ("ok", 4))
        self.assertEqual(bodies[1]["messages"][1]["content"], SIGNED)
        self.assertEqual(
            bodies[1]["messages"][3]["content"],
            [{"type": "thinking", "thinking": "想"}, {"type": "text", "text": "a2"}],
        )
        self.assertEqual(
            bodies[2]["messages"][1]["content"],
            [{"type": "thinking", "thinking": "想"}, {"type": "text", "text": "a1"}],
        )
        self.assertEqual(
            bodies[3]["messages"][1]["content"], [{"type": "text", "text": "a1"}]
        )
        self.assertEqual(
            bodies[3]["messages"][3]["content"], [{"type": "text", "text": "a2"}]
        )
        self.assertEqual(
            [
                (t.get("as_text"), t.get("drop_thinking"))
                for t in conv.turns
                if t["role"] == "assistant"
            ],
            [(True, True), (True, True)],
        )
        with self.assertRaises(RuntimeError):
            self.send(conv, entry("anthropic"), replies.Unverified("bad", 1))

    def test_anthropic_drop_thinking_does_not_mark_other_endpoints_as_text(
        self,
    ) -> None:
        conv = Conversation(
            "",
            [
                user("q1"),
                answer(
                    "gemini-interactions",
                    "g1",
                    base_url="http://g/v1beta",
                    interaction_id="i1",
                    thinking="想",
                ),
                user("q2"),
            ],
        )
        reply, bodies = self.send(
            conv,
            entry("anthropic"),
            replies.Unverified("bad", 1),
            Reply("ok", ({},)),
        )
        self.assertEqual(reply.text, "ok")
        self.assertEqual(
            bodies[1]["messages"][1]["content"], [{"type": "text", "text": "g1"}]
        )
        self.assertEqual(
            (conv.turns[1].get("as_text"), conv.turns[1].get("drop_thinking")),
            (None, True),
        )
        # Switching back to Gemini still resumes interaction i1.
        conv.turns.append(answer("anthropic", "ok"))
        conv.turns.append(user("q3"))
        gemini_body = wire.body(
            entry("gemini-interactions", base_url="http://g/v1beta"),
            conv,
            None,
            search=False,
        )
        self.assertEqual(gemini_body.get("previous_interaction_id"), "i1")

    def test_gpt_sends_only_the_answer_holding_the_named_item_as_text(self) -> None:
        def items(n: int) -> list[dict[str, Any]]:
            return [{"type": "reasoning", "id": f"rs_{n}", "encrypted_content": "E"}]

        conv = Conversation(
            "",
            [
                user("q1"),
                answer("openai-responses", "a1", raw=items(1)),
                user("q2"),
                answer("openai-responses", "a2", raw=items(2)),
                user("q3"),
            ],
        )
        self.send(
            conv,
            entry("openai-responses"),
            replies.Unverified("bad", "rs_2"),
            Reply("ok", ({},)),
        )
        self.assertEqual(
            [t.get("as_text") for t in conv.turns if t["role"] == "assistant"],
            [None, True],
        )

    def test_gemini_rebuilds_the_conversation_once_for_a_gone_interaction_or_an_unreadable_signature(
        self,
    ) -> None:
        for error in (
            replies.Gone("404"),
            replies.Unverified("thought signature", None),
        ):
            conv = Conversation(
                "",
                [
                    user("q1"),
                    answer("gemini-interactions", "g1", interaction_id="i1"),
                    user("q2"),
                ],
            )
            _, bodies = self.send(
                conv, entry("gemini-interactions"), error, Reply("ok", ({},))
            )
            self.assertEqual(
                (
                    "previous_interaction_id" in bodies[0],
                    "previous_interaction_id" in bodies[1],
                ),
                (True, False),
            )
        with self.assertRaises(RuntimeError):
            self.send(
                Conversation(
                    "",
                    [
                        user("q1"),
                        answer("gemini-interactions", "g1", interaction_id="i1"),
                        user("q2"),
                    ],
                ),
                entry("gemini-interactions"),
                replies.Gone("404"),
                replies.Gone("404"),
            )

    def test_paused_turns_keep_each_call_s_usage_and_raise_when_pause_limit_is_exhausted(
        self,
    ) -> None:
        conv = Conversation("", [user("q")])
        first = Reply(
            "前半",
            ({"input_tokens": 10},),
            raw=({"type": "text", "text": "前半"},),
            paused=True,
        )
        second = Reply(
            "后半",
            ({"input_tokens": 20},),
            raw=({"type": "text", "text": "后半"},),
        )
        reply, bodies = self.send(conv, entry("anthropic"), first, second)
        self.assertEqual(
            (reply.text, reply.usage, len(bodies)),
            ("前半后半", ({"input_tokens": 10}, {"input_tokens": 20}), 2),
        )
        conversation.answered(conv, entry("anthropic"), reply)
        self.assertEqual(
            conv.turns[-1].get("usage"),
            [{"input_tokens": 10}, {"input_tokens": 20}],
        )

        forever = [
            Reply("半", ({},), raw=({"type": "text", "text": "半"},), paused=True)
            for _ in range(dispatch.PAUSES + 1)
        ]
        with self.assertRaisesRegex(RuntimeError, "连续暂停"):
            self.send(Conversation("", [user("q")]), entry("anthropic"), *forever)


class PartTest(unittest.TestCase):
    def test_a_file_of_utf8_text_goes_as_text_and_others_in_the_part_each_api_defines(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as d:
            note, image = Path(d, "n.md"), Path(d, "p.png")
            note.write_text("文字", encoding="utf-8")
            image.write_bytes(b"\x89PNG\r\n\x1a\n\x00\xff")
            kinds = {
                protocol: wire.part(Media.of(image), protocol)["type"]
                for protocol in PROTOCOLS
            }
            texts = {
                wire.part(Media.of(note), protocol)["text"] for protocol in PROTOCOLS
            }
        self.assertEqual(
            kinds,
            {
                "openai-responses": "input_image",
                "gemini-interactions": "image",
                "anthropic": "image",
            },
        )
        self.assertEqual(texts, {"文字"})

    def test_a_file_of_utf8_text_goes_as_text_whatever_its_extension(self) -> None:
        # .diff gives no MIME type, and on Windows .ts gives a video type.
        with tempfile.TemporaryDirectory() as d:
            files = [Path(d, name) for name in ("c.diff", "s.ts")]
            for file in files:
                file.write_text("+ 改动", encoding="utf-8")
            texts = {
                wire.part(Media.of(file), protocol)["text"]
                for file in files
                for protocol in PROTOCOLS
            }
        self.assertEqual(texts, {"+ 改动"})

    def test_cli_imports_do_not_load_http_sdks(self) -> None:
        scripts_dir = Path(__file__).resolve().parent.parent
        probe = (
            "import sys; "
            f"sys.path.insert(0, {str(scripts_dir)!r}); "
            "from reader_testing import dispatch; "
            "bad = [m for m in ('reader_testing.backends.streams', 'anthropic', 'openai', 'google.genai') if m in sys.modules]; "
            "assert not bad, bad"
        )
        completed = subprocess.run(
            [sys.executable, "-c", probe], capture_output=True, text=True
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_invalid_inputs_and_impossible_recovery_combinations_fail_fast(
        self,
    ) -> None:
        with self.assertRaises(ValueError):
            schema.mismatch(None, {"type": "strng"})
        with self.assertRaises(ValueError):
            dispatch.send(entry("anthropic"), Conversation("", []), None)
        with self.assertRaises(ValueError):
            dispatch.send(
                entry("anthropic"),
                Conversation("", [user("q"), answer("anthropic", "a")]),
                None,
            )
        with (
            mock.patch.object(
                streams, "stream", return_value=Reply("半", ({},), paused=True)
            ),
            self.assertRaisesRegex(RuntimeError, "暂停续接"),
        ):
            dispatch.send(
                entry("openai-responses"), Conversation("", [user("q")]), None
            )


if __name__ == "__main__":
    unittest.main()
