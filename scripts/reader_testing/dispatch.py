"""Unified turn dispatch, retry backoff, pause continuation, and signature/session fallback across all backends.

HTTP SDK streaming (backends.streams) is imported lazily on the first HTTP request so CLI-only runs never load
anthropic, openai, google-genai, or pydantic_core.
"""

import time
from collections.abc import Callable

from reader_testing import schema as json_schema
from reader_testing.backends import agy, claude_cli, wire
from reader_testing.conversation import Conversation, same_endpoint
from reader_testing.endpoints import Entry
from reader_testing.replies import (
    BACKOFF,
    Body,
    Citation,
    Gone,
    Reply,
    Retryable,
    Unverified,
)

# A search turn the server paused is continued at most this many times.
PAUSES = 5


def send(
    entry: Entry,
    conv: Conversation,
    effort: str | None,
    search: bool = False,
    advance: bool = True,
    schema: Body | None = None,
    on_start: Callable[[str], None] | None = None,
    on_retry: Callable[[int, Exception], None] | None = None,
) -> Reply:
    """Answers the conversation's last user turn, in JSON that conforms to schema when one is given. A paused Anthropic
    search turn is continued up to PAUSES times; failures each call can recover from are handled in _answer().

    Does not append the reply (conversation.answered() does that), but recovery from Gone or Unverified may mark earlier
    turns of conv with as_text or drop_thinking so later retries and saves keep the downgraded state.
    """
    if not conv.turns or conv.turns[-1]["role"] != "user":
        raise ValueError("发送请求前，对话的最后一轮必须是用户轮。")

    def answer(continuing: Reply | None) -> Reply:
        return _answer(
            entry,
            conv,
            effort,
            search=search,
            advance=advance,
            continuing=continuing,
            schema=schema,
            on_start=on_start,
            on_retry=on_retry,
        )

    reply = answer(None)
    for _ in range(PAUSES):
        if not reply.paused:
            break
        if entry["protocol"] != "anthropic":
            raise RuntimeError(f"{entry['protocol']} 不支持暂停续接")
        reply = _joined(reply, answer(reply))
    if reply.paused:
        raise RuntimeError(
            f"服务端连续暂停 {PAUSES + 1} 次后回答仍未结束，没有得到完整的回答。"
        )
    if schema and not reply.refusal:
        json_schema.conforming(reply, schema)
    return reply


def _answer(
    entry: Entry,
    conv: Conversation,
    effort: str | None,
    *,
    search: bool,
    advance: bool,
    continuing: Reply | None,
    schema: Body | None,
    on_start: Callable[[str], None] | None,
    on_retry: Callable[[int, Exception], None] | None,
) -> Reply:
    """One request and its recoveries. Each _downgraded() returning True removes the answers it marked from its own
    selection, so recoveries terminate within at most two steps per answer of this endpoint.
    """
    attempt = 0
    while True:
        try:
            return _attempt(
                entry,
                conv,
                effort,
                search=search,
                advance=advance,
                continuing=continuing,
                schema=schema,
                on_start=on_start,
            )
        except (Gone, Unverified) as e:
            if not _downgraded(conv, entry, e):
                raise RuntimeError(str(e)) from None
        except Retryable as e:
            if attempt >= len(BACKOFF):
                raise
            if on_retry:
                on_retry(attempt + 1, e)
            time.sleep(BACKOFF[attempt])
            attempt += 1


def _attempt(
    entry: Entry,
    conv: Conversation,
    effort: str | None,
    *,
    search: bool,
    advance: bool,
    continuing: Reply | None,
    schema: Body | None,
    on_start: Callable[[str], None] | None,
) -> Reply:
    match entry["protocol"]:
        case "antigravity-cli":
            return agy.run(
                entry, agy.request(entry, conv, search, schema), effort, on_start
            )
        case "claude-cli":
            return claude_cli.run(
                entry,
                claude_cli.request(entry, conv, search, schema),
                effort,
                on_start,
            )
        case _:
            from reader_testing.backends import streams

            return streams.stream(
                entry,
                wire.body(
                    entry,
                    conv,
                    effort,
                    search=search,
                    advance=advance,
                    continuing=continuing,
                    schema=schema,
                ),
                on_start,
            )


def _downgraded(conv: Conversation, entry: Entry, error: Gone | Unverified) -> bool:
    """Downgrades earlier answers after a recoverable Gone or Unverified error and returns whether any changed.

    Only valid (protocol, error, where) combinations are accepted; impossible combinations raise AssertionError instead
    of silently falling back to a broad downgrade.
    """
    match entry["protocol"], error:
        case "anthropic", Unverified(where=int() | None as where):
            in_scope = [
                i
                for i, t in enumerate(conv.turns)
                if t["role"] == "assistant"
                and (
                    not isinstance(where, int)
                    or any(u.get("system") for u in conv.turns)
                    or i >= where
                )
            ]
            if signed := [
                i for i in in_scope if wire.replays_signed(conv.turns[i], entry)
            ]:
                for i in signed:
                    conv.turns[i]["as_text"] = True
                return True
            if thinking := [
                i for i in in_scope if wire.renders_thinking(conv.turns[i])
            ]:
                for i in thinking:
                    conv.turns[i]["as_text"] = True
                    conv.turns[i]["drop_thinking"] = True
                return True
            return False
        case "openai-responses", Unverified(where=str() | None as where):
            answers = [
                i
                for i, t in enumerate(conv.turns)
                if t["role"] == "assistant" and same_endpoint(t, entry)
            ]
            marked = (
                [
                    i
                    for i in answers
                    if any(
                        item.get("id") == where
                        for item in conv.turns[i].get("raw") or []
                    )
                ]
                if isinstance(where, str)
                else answers
            )
        case ("gemini-interactions", Gone() | Unverified(where=None)) | (
            "antigravity-cli" | "claude-cli",
            Gone(),
        ):
            marked = [
                i
                for i, t in enumerate(conv.turns)
                if t["role"] == "assistant" and same_endpoint(t, entry)
            ]
        case protocol, _:
            raise AssertionError(f"{protocol} 不应产生恢复异常 {error!r}")
    for i in marked:
        conv.turns[i]["as_text"] = True
    return bool(marked)


def _joined(first: Reply, rest: Reply) -> Reply:
    """A paused Claude turn and its continuation as one answer."""
    offset = len(first.text)
    citations = first.citations + tuple(
        Citation(c.end + offset, c.url, c.title) for c in rest.citations
    )
    thinking = "\n\n".join(t for t in (first.thinking, rest.thinking) if t)
    return Reply(
        first.text + rest.text,
        first.usage + rest.usage,
        rest.refusal,
        None,
        first.searches + rest.searches,
        citations,
        first.raw + rest.raw,
        rest.paused,
        thinking,
    )
