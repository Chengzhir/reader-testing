import argparse
import contextlib
import io
import json
import sys
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast
from unittest import mock

import reader_test
from reader_testing import dispatch, materials, reader, report, schema
from reader_testing.conversation import Conversation, Media
from reader_testing.endpoints import Entry
from reader_testing.replies import Reply

UNITS = ["第一句。", "第二句。", "第三句。"]
CLAUDE = cast(
    Entry,
    {"protocol": "anthropic", "base_url": "http://x/v1", "model": "m", "api_key": "k"},
)


class Sent:
    """A stand-in for models.send that answers from a script and records what each call had in its conversation."""

    def __init__(self, answer: Callable[[Conversation], Reply | Exception]) -> None:
        self.answer = answer
        self.calls: list[tuple[str, list[str], bool]] = []
        self.schemas: list[dict[str, Any] | None] = []

    def __call__(
        self,
        entry: Entry,
        conv: Conversation,
        effort: str | None,
        search: bool = False,
        advance: bool = True,
        schema: dict[str, Any] | None = None,
        **_: Any,
    ) -> Reply:
        self.calls.append((conv.system, [t["text"] for t in conv.turns], advance))
        self.schemas.append(schema)
        outcome = self.answer(conv)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def json_reply(payload: dict[str, Any]) -> Reply:
    return Reply(json.dumps(payload, ensure_ascii=False), ({"output_tokens": 1},))


class AskTest(unittest.TestCase):
    def test_an_answer_goes_into_the_conversation_and_a_refusal_leaves_it_as_it_was(
        self,
    ) -> None:
        conv = Conversation("你是读者。")
        sent = Sent(lambda c: json_reply({"belief": "好"}))
        with mock.patch.object(dispatch, "send", sent):
            parsed, usage = reader.ask(
                CLAUDE, conv, [("读", False)], None, reader.RESTATED
            )
        self.assertEqual(
            (parsed, len(usage), sent.schemas),
            ({"belief": "好"}, 1, [reader.RESTATED]),
        )
        self.assertEqual([t["role"] for t in conv.turns], ["user", "assistant"])
        with mock.patch.object(
            dispatch, "send", Sent(lambda c: Reply("", ({},), refusal="cyber"))
        ):
            parsed, _ = reader.ask(
                CLAUDE, conv, [("再读", False)], None, reader.RESTATED
            )
        self.assertEqual((parsed["refusal"], len(conv.turns)), ("cyber", 2))


KEY: materials.Key = {
    "questions": [{"q": "槽的编号是什么？", "a": "数组下标"}],
    "open_questions": [{"q": "槽编号从 0 开始对排查有什么影响？"}],
}


class RunTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.dir / "units.json").write_text(json.dumps(UNITS, ensure_ascii=False))
        (self.dir / "persona.txt").write_text("你是读者。")
        (self.dir / "key.json").write_text(json.dumps(KEY, ensure_ascii=False))

    def run_reader(
        self,
        mode: str,
        fields: list[str] | None = None,
        key: bool = True,
        no_open_questions: bool = False,
        answer: Callable[[Conversation], Reply | Exception] = lambda c: json_reply(
            {"belief": "好", "notes": ["记"]}
        ),
        stdout: io.StringIO | None = None,
    ) -> tuple[dict[str, Any], Sent]:
        sent = Sent(answer)
        args = argparse.Namespace(
            config=None,
            endpoint="claude",
            model=None,
            effort=None,
            mode=mode,
            fields=fields,
            key=str(self.dir / "key.json") if key else None,
            no_open_questions=no_open_questions,
            units=str(self.dir / "units.json"),
            persona=[str(self.dir / "persona.txt")],
            out=str(self.dir / "out"),
            notes_cap=5,
            lookback=2,
        )
        with (
            mock.patch.object(reader_test.endpoints, "load", return_value={}),
            mock.patch.object(
                reader_test.endpoints, "endpoint", return_value=dict(CLAUDE)
            ),
            mock.patch.object(dispatch, "send", sent),
            contextlib.redirect_stdout(stdout or io.StringIO()),
        ):
            reader_test.run(args)
        return json.loads((self.dir / "out" / f"{mode}-m.json").read_text()), sent

    def test_whole_reading_gives_the_material_with_the_first_turn_and_asks_each_kind_of_question_in_a_turn_of_its_own(
        self,
    ) -> None:
        out = io.StringIO()
        result, sent = self.run_reader("whole", stdout=out)
        self.assertEqual(
            [s["k"] for s in result["steps"]],
            ["report", "restatement", "questions", "opinions", "general_open"],
        )
        self.assertIn(
            "turns: report, restatement, questions, opinions, general_open",
            out.getvalue(),
        )
        firsts = [turns[-1] for _, turns, _ in sent.calls]
        self.assertIn("[1] 第一句。", firsts[0])
        self.assertIn("[3] 第三句。", firsts[0])
        self.assertTrue(all("第一句" not in text for text in firsts[1:]))
        self.assertNotIn("没有标准答案", firsts[3])
        self.assertNotIn("按你自己的知识、立场与目的", firsts[3])
        self.assertIn(reader.GENERAL_OPEN_AFTER, firsts[4])
        self.assertEqual(
            [advance for *_, advance in sent.calls], [True, True, True, True, False]
        )
        self.assertEqual({system for system, *_ in sent.calls}, {"你是读者。"})
        self.assertEqual(
            sent.schemas[1:],
            [
                reader.RESTATED,
                reader.ANSWERED,
                reader.OPINED,
                reader.GENERAL_OPINED,
            ],
        )
        self.assertEqual(
            list((sent.schemas[0] or {})["properties"]), list(reader.WHOLE_FIELDS)
        )
        self.assertEqual(
            result["open_questions"], ["槽编号从 0 开始对排查有什么影响？"]
        )
        self.assertEqual(result["general_open"], reader.GENERAL_OPEN_AFTER)
        saved = Conversation.load(self.dir / "out" / "conv_whole-m.json")
        self.assertEqual(
            (len(saved.turns), saved.endpoint, saved.model), (10, "claude", "m")
        )

    def test_a_whole_reader_with_no_fields_asks_questions_and_default_general_open(
        self,
    ) -> None:
        result, sent = self.run_reader("whole", fields=[])
        self.assertEqual(
            [s["k"] for s in result["steps"]], ["questions", "opinions", "general_open"]
        )
        self.assertIn("[1] 第一句。", sent.calls[0][1][-1])
        self.assertIn("槽的编号是什么？", sent.calls[0][1][-1])

    def test_general_open_alone_runs_by_default_without_key_and_can_be_disabled(
        self,
    ) -> None:
        result, sent = self.run_reader("whole", fields=[], key=False)
        self.assertEqual([s["k"] for s in result["steps"]], ["general_open"])
        self.assertEqual(result["open_questions"], [])
        self.assertEqual(result["general_open"], reader.GENERAL_OPEN_ALONE)
        self.assertIn(reader.GENERAL_OPEN_ALONE, sent.calls[0][1][0])
        self.assertNotIn("还有什么想法", sent.calls[0][1][0])
        with self.assertRaisesRegex(SystemExit, "没有要读者回答的"):
            self.run_reader("whole", fields=[], key=False, no_open_questions=True)

    def test_no_open_questions_conflicts_with_nonempty_open_questions_only(
        self,
    ) -> None:
        with self.assertRaisesRegex(SystemExit, "--no-open-questions"):
            self.run_reader("whole", no_open_questions=True)
        (self.dir / "key.json").write_text(
            json.dumps(
                {
                    "questions": [{"q": "槽的编号是什么？", "a": "数组下标"}],
                    "open_questions": [],
                },
                ensure_ascii=False,
            )
        )
        result, _ = self.run_reader("whole", fields=[], no_open_questions=True)
        self.assertEqual([s["k"] for s in result["steps"]], ["questions"])
        self.assertEqual(result["open_questions"], [])
        self.assertIsNone(result["general_open"])

    def test_an_incremental_reader_reads_in_one_conversation_and_needs_a_unit_field(
        self,
    ) -> None:
        result, sent = self.run_reader(
            "incremental", fields=["belief", "restatement"], key=False
        )
        self.assertEqual(
            [s["k"] for s in result["steps"]], [1, 2, 3, "restatement", "general_open"]
        )
        self.assertEqual([len(turns) for _, turns, _ in sent.calls], [1, 3, 5, 7, 9])
        self.assertIn("[1] 第一句。", sent.calls[0][1][0])
        self.assertNotIn("第二句", sent.calls[0][1][0])
        self.assertIn("[2] 第二句。", sent.calls[1][1][-1])
        with self.assertRaisesRegex(SystemExit, "递增模式至少要选一个"):
            self.run_reader("incremental", fields=["restatement"])

    def test_a_notes_reader_reads_each_unit_in_a_call_of_its_own_and_answers_from_its_notes(
        self,
    ) -> None:
        result, sent = self.run_reader("notes", fields=["belief"])
        self.assertEqual(
            [s["k"] for s in result["steps"]],
            [1, 2, 3, "questions", "opinions", "general_open"],
        )
        self.assertEqual([len(turns) for _, turns, _ in sent.calls[:3]], [1, 1, 1])
        self.assertIn("- 记", sent.calls[3][1][-1])
        self.assertNotIn("第一句", sent.calls[3][1][-1])
        self.assertNotIn("第一句", sent.calls[4][1][-1])
        self.assertNotIn("第一句", sent.calls[5][1][-1])
        with self.assertRaisesRegex(SystemExit, "笔记模式没有要读者报告的内容"):
            self.run_reader("notes", fields=[], key=False, no_open_questions=True)

    def test_a_refusal_ends_the_run_with_what_was_done_saved_and_a_result_already_there_is_not_overwritten(
        self,
    ) -> None:
        def refuse_second(conv: Conversation) -> Reply:
            return (
                Reply("", ({},), refusal="reasoning_extraction")
                if len(conv.turns) > 1
                else json_reply({"belief": "好"})
            )

        with self.assertRaisesRegex(
            SystemExit, "第 2 个单元被 Anthropic 的安全分类器拒答"
        ):
            self.run_reader("incremental", fields=["belief"], answer=refuse_second)
        saved = json.loads((self.dir / "out" / "incremental-m.json").read_text())
        self.assertEqual([s["k"] for s in saved["steps"]], [1, 2])
        with self.assertRaisesRegex(SystemExit, "已经存在"):
            self.run_reader("incremental", fields=["belief"])

    def test_a_file_of_the_material_is_read_from_a_copy_that_keeps_its_name_and_empty_fields_keeps_visual_facts(
        self,
    ) -> None:
        image = self.dir / "a.png"
        image.write_bytes(b"\x89PNG\x00\xff")
        (self.dir / "units.json").write_text(
            json.dumps(["第一句。", {"file": str(image)}], ensure_ascii=False)
        )
        _, sent = self.run_reader("whole", fields=["bindings"], key=False)
        copies = list((self.dir / "out" / "files").rglob("a.png"))
        self.assertEqual(len(copies), 1)
        self.assertEqual(copies[0].read_bytes(), b"\x89PNG\x00\xff")
        self.assertIn("[2] （a.png）", sent.calls[0][1][0])
        self.assertIn("视觉", sent.calls[0][1][0])

        (self.dir / "out2").mkdir()
        sent2 = Sent(lambda c: json_reply({"opinion": "行"}))
        args = argparse.Namespace(
            config=None,
            endpoint="claude",
            model=None,
            effort=None,
            mode="whole",
            fields=[],
            key=None,
            no_open_questions=False,
            units=str(self.dir / "units.json"),
            persona=[str(self.dir / "persona.txt")],
            out=str(self.dir / "out2"),
            notes_cap=5,
            lookback=2,
        )
        with (
            mock.patch.object(reader_test.endpoints, "load", return_value={}),
            mock.patch.object(
                reader_test.endpoints, "endpoint", return_value=dict(CLAUDE)
            ),
            mock.patch.object(dispatch, "send", sent2),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            reader_test.run(args)
        self.assertIn(reader.VISUAL_FACTS, sent2.calls[0][1][0])
        self.assertNotIn(reader.VISUAL_BINDINGS, sent2.calls[0][1][0])

    def test_multiple_persona_files_are_joined_in_order(self) -> None:
        extra = self.dir / "extra.txt"
        extra.write_text("你熟悉这项规范。\n")
        sent = Sent(lambda c: json_reply({"opinion": "好"}))
        with (
            mock.patch.object(reader_test.endpoints, "load", return_value={}),
            mock.patch.object(
                reader_test.endpoints, "endpoint", return_value=dict(CLAUDE)
            ),
            mock.patch.object(dispatch, "send", sent),
            mock.patch.object(
                sys,
                "argv",
                [
                    "reader_test.py",
                    "run",
                    "--units",
                    str(self.dir / "units.json"),
                    "--persona",
                    str(self.dir / "persona.txt"),
                    str(extra),
                    "--mode",
                    "whole",
                    "--fields",
                    "--endpoint",
                    "claude",
                    "--out",
                    str(self.dir / "out_multi"),
                ],
            ),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            reader_test.main()
        self.assertEqual(sent.calls[0][0], "你是读者。\n\n你熟悉这项规范。")

    def test_load_key_and_referent_bounds_reject_invalid_inputs(self) -> None:
        key_path = self.dir / "bad_key.json"
        cases: list[tuple[Any, str]] = [
            (["not-a-dict"], r"\$ 应为 object"),
            ({"unknown": []}, r"多出字段 unknown"),
            ({"questions": "bad"}, r"\$\.questions 应为 array"),
            (
                {"open_questions": ["直接写字符串"]},
                r"\$\.open_questions\[0\] 应为 object",
            ),
            (
                {"open_questions": [{"q": "有问题？", "a": "有"}]},
                r"\$\.open_questions\[0\] 多出字段 a",
            ),
            ({"open_questions": [{"q": "   "}]}, "非空字符串 q"),
            (
                {
                    "open_questions": [
                        {"q": "读完以后，你对这份材料及其所涉的事项有什么想法？"}
                    ]
                },
                "重复",
            ),
            (
                {
                    "open_questions": [
                        {"q": "阅读完成后，你对这篇材料及其所涉的事项有什么看法？"}
                    ]
                },
                "重复",
            ),
            ({"open_questions": [{"q": "同一题？"}, {"q": "同一题"}]}, "重复"),
            ({"referents": [{"unit": 0, "expression": "它", "means": "x"}]}, "正整数"),
        ]
        for payload, pattern in cases:
            key_path.write_text(json.dumps(payload, ensure_ascii=False))
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(SystemExit, pattern):
                    materials.load_key(key_path)

        (self.dir / "key.json").write_text(
            json.dumps(
                {"referents": [{"unit": 4, "expression": "它", "means": "越界"}]},
                ensure_ascii=False,
            )
        )
        with self.assertRaisesRegex(SystemExit, "第 4 个单元"):
            self.run_reader("whole")


class NotesStepTest(unittest.TestCase):
    def run_step(
        self, k: int, *replies: dict[str, Any]
    ) -> tuple[reader.Step, list[str], list[dict[str, Any] | None]]:
        queue = iter(replies)
        sent = Sent(lambda c: json_reply(next(queue)))
        current = reader.Run(
            CLAUDE, None, Path("unused.json"), Conversation("你是读者。")
        )
        with mock.patch.object(dispatch, "send", sent):
            step = reader.notes_step(current, UNITS, k, ["笔记"], 5, 2, ["belief"])
        return step, [turns[-1] for _, turns, _ in sent.calls], sent.schemas

    def test_lookup_is_granted_within_the_budget_and_its_reason_kept(self) -> None:
        step, prompts, schemas = self.run_step(
            3, {"result": {"lookback": [1, 1, 2, 9], "why": "找主语"}}, {"notes": []}
        )
        self.assertEqual(
            (step["reply"], step.get("lookback"), step.get("why")),
            ({"notes": []}, [1, 2], ["找主语"]),
        )
        lookup_req = {"result": {"lookback": [1], "why": "找主语"}}
        assert schemas[0] is not None and schemas[1] is not None
        self.assertIsNone(schema.mismatch(lookup_req, schemas[0]))
        self.assertIsNotNone(schema.mismatch(lookup_req, schemas[1]))
        self.assertIn("[1] 第一句。", prompts[1])
        self.assertIn("[2] 第二句。", prompts[1])

    def test_a_request_for_nothing_new_withdraws_the_offer_once(self) -> None:
        step, prompts, schemas = self.run_step(
            3,
            {"result": {"lookback": [1], "why": "核对"}},
            {"result": {"lookback": [1], "why": "再看"}},
            {"lookback": [2]},
        )
        self.assertEqual(
            (step.get("lookback"), step.get("why"), step["reply"], len(prompts)),
            ([1], ["核对"], {"lookback": [2]}, 3),
        )
        lookup_req = {"result": {"lookback": [2], "why": "看下一句"}}
        assert schemas[1] is not None and schemas[2] is not None
        self.assertIsNone(schema.mismatch(lookup_req, schemas[1]))
        self.assertIsNotNone(schema.mismatch(lookup_req, schemas[2]))

    def test_while_lookup_is_offered_the_answer_is_either_a_request_or_the_report(
        self,
    ) -> None:
        offered, closed = reader.notes_schema(["belief"], 2), reader.notes_schema(
            ["belief"], 0
        )
        self.assertIsNone(
            schema.mismatch({"result": {"lookback": [1], "why": "查"}}, offered)
        )
        self.assertIsNone(
            schema.mismatch({"result": {"belief": "好", "notes": []}}, offered)
        )
        self.assertIsNotNone(
            schema.mismatch(
                {"result": {"lookback": [1], "why": "", "belief": "好"}}, offered
            )
        )
        self.assertIsNone(schema.mismatch({"belief": "好", "notes": []}, closed))
        self.assertIsNotNone(
            schema.mismatch({"result": {"lookback": [1], "why": "查"}}, closed)
        )


class ReportTest(unittest.TestCase):
    def test_report_lists_each_turn_s_answers_and_every_reader_under_each_open_question(
        self,
    ) -> None:
        runs: list[tuple[str, dict[str, Any]]] = [
            (
                "out/a/whole-argon.json",
                {
                    "steps": [
                        {
                            "k": "questions",
                            "reply": {
                                "answers": [{"q": "槽的编号是什么？", "a": "下标"}]
                            },
                        },
                        {
                            "k": "opinions",
                            "reply": {
                                "opinions": [{"n": 1, "a": "想问 flip 要不要关"}]
                            },
                        },
                    ]
                },
            ),
            (
                "out/b/notes-claude.json",
                {
                    "steps": [
                        {"k": 1, "reply": {"belief": "好"}},
                        {
                            "k": "opinions",
                            "reply": {"opinions": [{"n": "1", "a": "没有"}]},
                        },
                    ]
                },
            ),
        ]
        self.assertEqual(
            report.opinion_lines(KEY, runs),
            [
                "\nQ1: 槽编号从 0 开始对排查有什么影响？",
                "- out/a/whole-argon.json: 想问 flip 要不要关",
                "- out/b/notes-claude.json: 没有",
            ],
        )
        with tempfile.TemporaryDirectory() as d:
            path = Path(d, "r.json")
            path.write_text(json.dumps(runs[0][1], ensure_ascii=False))
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                reader_test.cmd_report(argparse.Namespace(runs=[str(path)], key=None))
        self.assertIn("[questions] Q: 槽的编号是什么？ A: 下标", printed.getvalue())

    def test_report_aggregates_heterogeneous_snapshots_general_open_and_error_states(
        self,
    ) -> None:
        runs: list[tuple[str, dict[str, Any]]] = [
            (
                "out/g1/whole-a.json",
                {
                    "open_questions": ["题A", "题B"],
                    "general_open": reader.GENERAL_OPEN_AFTER,
                    "steps": [
                        {
                            "k": "opinions",
                            "reply": {
                                "opinions": [
                                    {"n": 1, "a": "答A1"},
                                    {"n": 2, "a": "答B1"},
                                    {"n": 99, "a": "越界"},
                                    {"n": True, "a": "布尔"},
                                ]
                            },
                        },
                        {"k": "general_open", "reply": {"opinion": "总1"}},
                    ],
                },
            ),
            (
                "out/g2/whole-b.json",
                {
                    "open_questions": ["题B", "题C"],
                    "general_open": reader.GENERAL_OPEN_AFTER,
                    "steps": [
                        {
                            "k": "opinions",
                            "reply": {
                                "opinions": [
                                    {"n": 1, "a": "答B2"},
                                    {"n": 2, "a": "答C2"},
                                ]
                            },
                        },
                        {
                            "k": "general_open",
                            "reply": {"raw": "refusal", "refusal": "cyber"},
                        },
                    ],
                },
            ),
            (
                "out/g3/whole-c.json",
                {
                    "open_questions": [],
                    "general_open": reader.GENERAL_OPEN_ALONE,
                    "steps": [
                        {"k": "opinions", "reply": {"raw": "not json"}},
                        {"k": "general_open", "reply": {"opinion": "单独总"}},
                    ],
                },
            ),
        ]
        # Passing KEY must NOT overwrite g3's explicit empty open_questions snapshot.
        lines = report.opinion_lines(KEY, runs)
        self.assertEqual(
            lines,
            [
                "\nQ1: 题A",
                "- out/g1/whole-a.json: 答A1",
                "\nQ2: 题B",
                "- out/g1/whole-a.json: 答B1",
                "- out/g2/whole-b.json: 答B2",
                "\nQ3: 题C",
                "- out/g2/whole-b.json: 答C2",
                "\n（未对应到题干，n=99）",
                "- out/g1/whole-a.json: 越界",
                "\n（未对应到题干，n=True）",
                "- out/g1/whole-a.json: 布尔",
                "\n（未提供定向开放题题干）",
                "- out/g3/whole-c.json: [未输出有效 JSON]",
                f"\n默认开放题：{reader.GENERAL_OPEN_AFTER}",
                "- out/g1/whole-a.json: 总1",
                "- out/g2/whole-b.json: [被拒答：cyber]",
                f"\n默认开放题：{reader.GENERAL_OPEN_ALONE}",
                "- out/g3/whole-c.json: 单独总",
            ],
        )
        with tempfile.TemporaryDirectory() as d:
            paths: list[str] = []
            for idx, (_, payload) in enumerate(runs):
                p = Path(d, f"r{idx}.json")
                p.write_text(json.dumps(payload, ensure_ascii=False))
                paths.append(str(p))
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                reader_test.cmd_report(argparse.Namespace(runs=paths, key=None))
        out = printed.getvalue()
        self.assertIn("## 开放题（不计分，仅供参考）", out)
        self.assertIn(
            "默认开放题：读完以后，你对这份材料及其所涉的事项还有什么想法？", out
        )
        self.assertIn("总1", out)

    def test_whole_mode_uses_backrefs_and_report_reads_both_backrefs_and_legacy_reread(
        self,
    ) -> None:
        self.assertIn("backrefs", reader.WHOLE_FIELDS)
        self.assertIn("backrefs", reader.WHOLE_SCHEMAS)
        self.assertNotIn("reread", reader.WHOLE_FIELDS)
        self.assertNotIn("reread", reader.WHOLE_SCHEMAS)
        runs = [
            {
                "steps": [
                    {
                        "k": "whole",
                        "reply": {"backrefs": [{"unit": 3, "why": "核对前文编号"}]},
                    }
                ]
            },
            {
                "steps": [
                    {
                        "k": "whole",
                        "reply": {"reread": [{"unit": 2, "why": "旧结果回溯"}]},
                    }
                ]
            },
        ]
        with tempfile.TemporaryDirectory() as d:
            paths: list[str] = []
            for idx, payload in enumerate(runs):
                p = Path(d, f"r{idx}.json")
                p.write_text(json.dumps(payload, ensure_ascii=False))
                paths.append(str(p))
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                reader_test.cmd_report(argparse.Namespace(runs=paths, key=None))
        out = printed.getvalue()
        self.assertIn("[3] backrefs: 核对前文编号", out)
        self.assertIn("[2] backrefs: 旧结果回溯", out)


class UsageTest(unittest.TestCase):
    def test_usage_is_summed_across_steps_and_nested_fields(self) -> None:
        steps: list[dict[str, Any]] = [
            {
                "usage": [
                    {
                        "prompt_tokens": 100,
                        "prompt_tokens_details": {"cached_tokens": 40},
                    }
                ]
            },
            {
                "usage": [
                    {
                        "prompt_tokens": 50,
                        "prompt_tokens_details": {"cached_tokens": 0},
                    },
                    {"prompt_tokens": 50},
                ]
            },
            {"usage": [{"attribution": {"items": {"msg_1": {"input_tokens": 7}}}}]},
            {"k": "old run without usage"},
        ]
        line = report.steps_usage_line(steps)
        self.assertIn("calls=4", line)
        self.assertIn("prompt_tokens=200", line)
        self.assertIn("prompt_tokens_details.cached_tokens=40", line)
        self.assertNotIn("msg_1", line)


class SplitTest(unittest.TestCase):
    def test_list_number_stays_with_its_item(self) -> None:
        units = materials.split_units(
            "On six paths:\n\n1. Image rects. They stay open.\n2. Converted frames.\n"
        )
        self.assertEqual(
            units,
            [
                "On six paths:",
                "1. Image rects.",
                "They stay open.",
                "2. Converted frames.",
            ],
        )

    def test_initials_do_not_end_a_sentence(self) -> None:
        units = materials.split_units(
            "P.S. Since changes are reviewed here, e.g. this one. Next.\n"
        )
        self.assertEqual(
            units, ["P.S. Since changes are reviewed here, e.g. this one.", "Next."]
        )

    def test_an_image_line_naming_a_local_file_becomes_that_file_and_a_non_text_input_one_unit(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as d:
            image = Path(d, "a.png")
            image.write_bytes(b"\x89PNG")
            svg = Path(d, "diagram.svg")
            svg.write_text("<svg><text>第一句。第二句。</text></svg>")
            plain = Path(d, "README")
            plain.write_text("第一句。第二句。")
            units = materials.split_units(
                "第一句。\n\n![图](a.png)\n\n![远程](https://x.example/y.png)\n",
                Path(d),
            )
            self.assertEqual(
                units,
                [
                    "第一句。",
                    Media(str(image.resolve()), "image/png"),
                    "![远程](https://x.example/y.png)",
                ],
            )
            self.assertEqual(
                materials.split_file(svg),
                [Media(str(svg.resolve()), "text/plain")],
            )
            self.assertEqual(materials.split_file(plain), ["第一句。", "第二句。"])
            with (
                contextlib.chdir(d),
                mock.patch.object(
                    sys,
                    "argv",
                    ["reader_test.py", "split", "a.png", "--out", "units.json"],
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                reader_test.main()
                self.assertEqual(
                    json.loads(Path("units.json").read_text()),
                    [{"file": str(image.resolve())}],
                )


if __name__ == "__main__":
    unittest.main()
