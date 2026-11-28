"""Formatting reader-testing runs and open-question answers for scoring."""

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from reader_testing import replies
from reader_testing.materials import Key, Referent
from reader_testing.reader import GENERAL_OPEN_AFTER, GENERAL_OPEN_ALONE


def steps_usage_line(steps: Iterable[Mapping[str, Any]]) -> str:
    return replies.usage_line(
        usage for step in steps for usage in step.get("usage", [])
    )


def _open_index(raw: Any) -> int | None:
    if type(raw) is int:
        return raw
    if isinstance(raw, str) and raw.isdigit():
        return int(raw)
    return None


def _error_marker(reply: Mapping[str, Any]) -> str | None:
    if declined := reply.get("refusal"):
        return f"[被拒答：{declined}]"
    if "raw" in reply:
        return "[未输出有效 JSON]"
    return None


def opinion_lines(key: Key, runs: Iterable[tuple[str, Mapping[str, Any]]]) -> list[str]:
    """Groups directed and catch-all open-question responses across readers under each prompt stem."""
    # Preserve fallback for older result files lacking recorded open_questions.
    legacy = [q["q"] for q in key.get("open_questions", [])]
    directed: dict[str, list[str]] = {}
    fallback: dict[str, list[str]] = {}
    general: dict[str, list[str]] = {}
    for name, result in runs:
        qs: list[str] = (
            [str(x) for x in cast(list[Any], result["open_questions"])]
            if "open_questions" in result
            else legacy
        )
        for q in qs:
            directed.setdefault(q, [])
        g_stem: str | None = (
            cast(str | None, result.get("general_open"))
            if "general_open" in result
            else None
        )
        for s in cast(list[Mapping[str, Any]], result["steps"]):
            r = cast(Mapping[str, Any], s["reply"])
            k = s["k"]
            err = _error_marker(r)
            if k == "opinions":
                if err:
                    if qs:
                        for q in qs:
                            directed.setdefault(q, []).append(f"- {name}: {err}")
                    else:
                        fallback.setdefault("（未提供定向开放题题干）", []).append(
                            f"- {name}: {err}"
                        )
                    continue
                for o in cast(list[Mapping[str, Any]], r.get("opinions", [])):
                    raw_n = o.get("n")
                    idx = _open_index(raw_n)
                    if idx is not None and 1 <= idx <= len(qs):
                        directed.setdefault(qs[idx - 1], []).append(
                            f"- {name}: {o.get('a')}"
                        )
                    else:
                        fallback.setdefault(
                            f"（未对应到题干，n={raw_n!r}）", []
                        ).append(f"- {name}: {o.get('a')}")
            elif k == "general_open":
                label = g_stem or (GENERAL_OPEN_AFTER if qs else GENERAL_OPEN_ALONE)
                if err:
                    general.setdefault(label, []).append(f"- {name}: {err}")
                elif "opinion" in r:
                    general.setdefault(label, []).append(
                        f"- {name}: {r.get('opinion')}"
                    )
    lines: list[str] = []
    for n, (q, items) in enumerate(directed.items(), 1):
        if items:
            lines.append(f"\nQ{n}: {q}")
            lines.extend(items)
    for label, items in fallback.items():
        lines.append(f"\n{label}")
        lines.extend(items)
    for q, items in general.items():
        if items:
            lines.append(f"\n默认开放题：{q}")
            lines.extend(items)
    return lines


def print_report(run_paths: Sequence[str], key: Key) -> None:
    want: dict[int, list[Referent]] = {}
    for r in key.get("referents", []):
        want.setdefault(r["unit"], []).append(r)
    runs: list[tuple[str, dict[str, Any]]] = [
        (path, json.loads(Path(path).read_text())) for path in run_paths
    ]
    for path, result in runs:
        print(f"\n## {path}")
        print(steps_usage_line(result["steps"]))
        for s in result["steps"]:
            r, k = s["reply"], s["k"]
            if declined := r.get("refusal"):
                print(f"[{k}] declined by Anthropic's classifier ({declined})")
            if "raw" in r:
                if not declined:
                    print(f"[{k}] reply was not JSON: {r['raw'][:160]!r}")
                continue
            for b in r.get("bindings", []):
                u = b.get("unit", k)
                exp = [
                    x
                    for x in want.get(u, [])
                    if x["expression"] in str(b.get("expression", ""))
                ]
                flag = (
                    "unsure "
                    if str(b.get("unsure", "")).lower() in ("true", "1", "yes")
                    else ""
                )
                if exp or flag:
                    print(
                        f"[{u}] {flag}{b.get('expression')} -> {b.get('means')} | key: {exp[0]['means'] if exp else '-'}"
                    )
            if r.get("revised"):
                print(f"[{k}] revised: {r['revised']}")
            for o in r.get("outside_knowledge", []):
                print(f"[{k}] outside: {o}")
            if s.get("lookback"):
                print(
                    f"[{k}] lookback {s['lookback']}: {' | '.join(map(str, s.get('why', [])))}"
                )
            # Keep compatibility with older result files that recorded backrefs as reread.
            for x in r["backrefs"] if "backrefs" in r else r.get("reread", []):
                print(f"[{x.get('unit')}] backrefs: {x.get('why')}")
            if "restatement" in r:
                print(f"[{k}] restatement: {r['restatement']}")
            for ans in r.get("answers", []):
                print(f"[{k}] Q: {ans.get('q')} A: {ans.get('a')}")
    if lines := opinion_lines(key, runs):
        print("\n## 开放题（不计分，仅供参考）")
        print("\n".join(lines))
