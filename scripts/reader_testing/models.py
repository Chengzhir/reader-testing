"""Unified turn dispatch, retry backoff, pause continuation, and signature/session fallback across all backends.

HTTP SDK streaming (backends.streams) is imported lazily on the first HTTP request so CLI-only runs never load
anthropic, openai, google-genai, or pydantic_core.
"""

import time
from collections.abc import Callable

from reader_testing import schema as json_schema
from reader_testing.backends import agy, claude_cli, wire
from reader_testing.conversation import Conversation, Turn, same_endpoint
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
    """Answers the conversation's last user turn, in JSON that conforms to schema when one is given. A paused search
    turn is continued up to PAUSES times; failures each call can recover from are handled in _answer(). The answer is
    not added to the conversation: conversation.answered() does that.
    """

    def answer(continuing: Reply | None) -> Reply:
        return _answer(
            entry, conv, effort, search, advance, continuing, schema, on_start, on_retry
        )

    reply = answer(None)
    for _ in range(PAUSES):
        if not reply.paused:
            break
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
    search: bool,
    advance: bool,
    continuing: Reply | None,
    schema: Body | None,
    on_start: Callable[[str], None] | None,
    on_retry: Callable[[int, Exception], None] | None,
) -> Reply:
    """One request and its recoveries. Each _send_as_text() returning True removes the answers it marked from its own
    selection, so recoveries terminate within at most two steps per answer of this endpoint.
    """
    attempt = 0
    while True:
        try:
            return _attempt(
                entry, conv, effort, search, advance, continuing, schema, on_start
            )
        except (Gone, Unverified) as e:
            if not _send_as_text(
                conv, entry, e.where if isinstance(e, Unverified) else None
            ):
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
                wire.body(entry, conv, effort, search, advance, continuing, schema),
                on_start,
            )


def _has_claude_signature(turn: Turn, entry: Entry) -> bool:
    return same_endpoint(turn, entry) and any(
        (b.get("type") == "thinking" and b.get("signature"))
        or b.get("type") == "redacted_thinking"
        for b in (turn.get("raw") or [])
    )


def _has_claude_thinking(turn: Turn) -> bool:
    return not turn.get("drop_thinking") and (
        bool(turn.get("thinking"))
        or any(b.get("type") == "thinking" for b in (turn.get("raw") or []))
    )


def _send_as_text(conv: Conversation, entry: Entry, where: int | str | None) -> bool:
    """Downgrades earlier answers after a 400 and returns whether any changed. For Claude, a thinking block is bound to
    the blocks before it, so the answer at the message index the error names is downgraded with every later answer (or
    every answer when a mid-conversation system message shifts message indices): first by stripping signatures into
    unsigned thinking blocks, and if the endpoint rejects unsigned thinking blocks as well, by dropping the thinking
    blocks. A Responses item is verified on its own, so only the answer holding it goes as text. where None on Gemini
    rebuilds the whole conversation without previous_interaction_id, and on CLI backends in a new session.
    """
    if entry["protocol"] == "anthropic":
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
            i for i in in_scope if _has_claude_signature(conv.turns[i], entry)
        ]:
            for i in signed:
                conv.turns[i]["as_text"] = True
            return True
        if thinking := [i for i in in_scope if _has_claude_thinking(conv.turns[i])]:
            for i in thinking:
                conv.turns[i]["as_text"] = True
                conv.turns[i]["drop_thinking"] = True
            return True
        return False
    answers = [
        i
        for i, t in enumerate(conv.turns)
        if t["role"] == "assistant" and same_endpoint(t, entry)
    ]
    match where:
        case str():
            marked = [
                i
                for i in answers
                if any(
                    item.get("id") == where for item in conv.turns[i].get("raw") or []
                )
            ]
        case _:
            marked = answers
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
