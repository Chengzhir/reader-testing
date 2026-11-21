"""Pure JSON request encoding for the three HTTP wire protocols (Anthropic, OpenAI Responses, Gemini Interactions).

This module has no third-party SDK imports, so CLI backends (claude_cli) can reuse Anthropic content block encoding
and tests can verify wire request bodies without loading HTTP SDKs.
"""

import base64
from pathlib import Path
from typing import cast

from reader_testing.conversation import (
    Conversation,
    Piece,
    Turn,
    instructions,
    merged,
    same_endpoint,
    turn_segments,
    utf8,
)
from reader_testing.endpoints import ApiProtocol, Entry
from reader_testing.replies import Body, Reply

# The largest max_output_tokens Google accepts for Gemini 4.
GEMINI_MAX_OUTPUT = 1_048_576
ANTHROPIC_MAX_OUTPUT = 64_000
# OpenAI takes audio by format name, which for these two differs from the MIME subtype.
AUDIO_FORMATS = {"mpeg": "mp3", "x-wav": "wav"}


def part(piece: Piece, protocol: ApiProtocol, role: str = "user") -> Body:
    """A piece of a message as the protocol's content part: text, or a file inline in base64 by its MIME type. A file
    whose bytes are UTF-8 text goes as text, which every model reads, whatever MIME type its extension gives; Google's
    Interactions take no plain-text document."""
    if isinstance(piece, str):
        if protocol == "openai-responses":
            return {
                "type": "output_text" if role == "assistant" else "input_text",
                "text": piece,
            }
        return {"type": "text", "text": piece}
    raw = Path(piece.path).read_bytes()
    if (text := utf8(raw)) is not None:
        return part(text, protocol, role)
    kind, _, subtype = piece.mime.partition("/")
    data = base64.b64encode(raw).decode()
    match protocol:
        case "gemini-interactions":
            return {
                "type": kind if kind in ("image", "audio", "video") else "document",
                "mime_type": piece.mime,
                "data": data,
            }
        case "anthropic" if kind == "image":
            return {
                "type": "image",
                "source": {"type": "base64", "media_type": piece.mime, "data": data},
            }
        case "anthropic" if piece.mime == "application/pdf":
            return {
                "type": "document",
                "source": {"type": "base64", "media_type": piece.mime, "data": data},
            }
        case "anthropic":
            raise ValueError(
                f"Anthropic 的接口不接受 {piece.mime} 类型的文件：{piece.path}"
            )
        case "openai-responses" if kind == "image":
            return {
                "type": "input_image",
                "image_url": f"data:{piece.mime};base64,{data}",
            }
        case "openai-responses" if kind == "audio":
            return {
                "type": "input_audio",
                "input_audio": {
                    "data": data,
                    "format": AUDIO_FORMATS.get(subtype, subtype),
                },
            }
        case "openai-responses":
            return {
                "type": "input_file",
                "filename": Path(piece.path).name,
                "file_data": f"data:{piece.mime};base64,{data}",
            }


def search_tools(protocol: ApiProtocol) -> list[Body]:
    match protocol:
        case "gemini-interactions":
            # url_context reads the pages the model names or finds; Google pairs it with search.
            return [{"type": "google_search"}, {"type": "url_context"}]
        case "openai-responses":
            return [{"type": "web_search"}]
        case "anthropic":
            return [
                {"type": "web_search_20250305", "name": "web_search", "max_uses": 5}
            ]


def _as_text(turn: Turn) -> str:
    """An answer for GPT when it cannot read the turn's raw output: the thinking in a <thinking> tag, then the answer."""
    thinking = turn.get("thinking", "")
    return (
        f"<thinking>\n{thinking}\n</thinking>\n\n{turn['text']}"
        if thinking
        else turn["text"]
    )


def _unsigned_thinking(turn: Turn) -> str:
    return "" if turn.get("drop_thinking") else turn.get("thinking", "")


def _anthropic_unsigned(turn: Turn) -> list[Body]:
    """An answer for Claude without a signature: an unsigned thinking block (unless dropped), then the text."""
    blocks: list[Body] = (
        [{"type": "thinking", "thinking": thinking}]
        if (thinking := _unsigned_thinking(turn))
        else []
    )
    if turn["text"] or not blocks:
        blocks.append({"type": "text", "text": turn["text"]})
    return blocks


def replays_signed(turn: Turn, entry: Entry) -> bool:
    """Whether an Anthropic request will replay signed or redacted thinking blocks from this turn."""
    return same_endpoint(turn, entry) and any(
        (b.get("type") == "thinking" and b.get("signature"))
        or b.get("type") == "redacted_thinking"
        for b in (turn.get("raw") or [])
    )


def renders_thinking(turn: Turn) -> bool:
    """Whether _anthropic_unsigned() will emit an unsigned thinking block for this turn."""
    return bool(_unsigned_thinking(turn))


def _marker(entry: Entry) -> Body | None:
    ttl = entry.get("cache_ttl")
    return (
        ({"type": "ephemeral"} | ({"ttl": "1h"} if ttl == "1h" else {}))
        if ttl
        else None
    )


def _anthropic_messages(entry: Entry, conv: Conversation, advance: bool) -> list[Body]:
    """The messages. An answer of this endpoint goes as it came; an instruction a user turn adds follows that turn as a
    mid-conversation system message. Breakpoints go where the segments mark them and, unless
    the last turn should not be cached, at the end of the last user turn."""
    marker = _marker(entry)
    messages: list[Body] = []
    last_user = max(
        (i for i, t in enumerate(conv.turns) if t["role"] == "user"), default=-1
    )
    for i, turn in enumerate(conv.turns):
        if turn["role"] == "assistant":
            raw = turn.get("raw") or []
            replay = same_endpoint(turn, entry) and bool(raw)
            messages.append(
                {
                    "role": "assistant",
                    "content": (
                        [dict(b) for b in raw] if replay else _anthropic_unsigned(turn)
                    ),
                }
            )
            continue
        blocks = [
            part(piece, "anthropic")
            | ({"cache_control": marker} if cached and marker else {})
            for piece, cached in turn_segments(turn)
        ]
        if (
            marker
            and advance
            and i == last_user
            and blocks
            and "cache_control" not in blocks[-1]
        ):
            blocks[-1] = blocks[-1] | {"cache_control": marker}
        messages.append({"role": "user", "content": blocks})
        if system := turn.get("system"):
            messages.append({"role": "system", "content": system})
    # Anthropic takes at most four breakpoints; the earliest go first, the latest ones are where later calls read.
    marked = [
        b
        for m in messages
        if isinstance(content := m["content"], list)
        for b in cast(list[Body], content)
        if "cache_control" in b
    ]
    for block in marked[:-4]:
        del block["cache_control"]
    return messages


def _responses_input(conv: Conversation, entry: Entry) -> list[Body]:
    items: list[Body] = []
    for turn in conv.turns:
        if turn["role"] == "assistant":
            if same_endpoint(turn, entry) and (raw := turn.get("raw")):
                items += [dict(item) for item in raw]
            else:
                items.append(
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            part(_as_text(turn), "openai-responses", "assistant")
                        ],
                    }
                )
            continue
        pieces = [
            part(piece, "openai-responses")
            for piece, _ in merged((p, False) for p, _ in turn_segments(turn))
        ]
        items.append({"type": "message", "role": "user", "content": pieces})
    return items


def _interactions_input(
    conv: Conversation, entry: Entry
) -> tuple[str | None, list[Body]]:
    """The interaction to go on from, the latest of this endpoint, and the turns after it as steps; the whole
    conversation as steps when there is none."""
    start, previous = 0, None
    for i, turn in enumerate(conv.turns):
        if (
            turn["role"] == "assistant"
            and same_endpoint(turn, entry)
            and turn.get("interaction_id")
        ):
            start, previous = i + 1, turn.get("interaction_id")
    return previous, [
        step for turn in conv.turns[start:] for step in _interactions_steps(turn)
    ]


def _interactions_steps(turn: Turn) -> list[Body]:
    if turn["role"] == "user":
        return [
            {
                "type": "user_input",
                "content": [
                    part(piece, "gemini-interactions")
                    for piece, _ in merged((p, False) for p, _ in turn_segments(turn))
                ],
            }
        ]
    # Gemini reads a thought step that has no signature, so another model's thinking goes as one before its answer.
    thought = (
        [{"type": "thought", "summary": [{"type": "text", "text": thinking}]}]
        if (thinking := turn.get("thinking"))
        else []
    )
    return [
        *thought,
        {
            "type": "model_output",
            "content": [part(turn["text"], "gemini-interactions")],
        },
    ]


def body(
    entry: Entry,
    conv: Conversation,
    effort: str | None,
    *,
    search: bool,
    advance: bool = True,
    continuing: Reply | None = None,
    schema: Body | None = None,
) -> Body:
    """The request for the conversation's last user turn. Search tools go with a turn that may search. Claude is offered
    them on every turn and turned off with tool_choice, since its earlier thinking blocks are bound to the tool list;
    the other APIs take the tools of each request afresh. advance False leaves the cache breakpoints where the earlier
    turns put them (the last turn of a run). continuing is a paused answer to go on with (Claude). schema, a JSON schema,
    constrains the answer."""
    model, protocol = entry["model"], entry["protocol"]
    if protocol in ("antigravity-cli", "claude-cli"):
        raise ValueError(f"{protocol} 的轮次不由 body 构造")
    tools = (
        search_tools(protocol)
        if entry.get("search", True) and (search or protocol == "anthropic")
        else None
    )
    off = tools is not None and not search
    match protocol:
        case "anthropic":
            messages = _anthropic_messages(entry, conv, advance)
            if continuing:
                messages.append(
                    {"role": "assistant", "content": [dict(b) for b in continuing.raw]}
                )
            out: Body = {
                "model": model,
                "max_tokens": entry.get("max_tokens", ANTHROPIC_MAX_OUTPUT),
                "stream": True,
                "messages": messages,
            }
            if conv.system:
                out["system"] = conv.system
            if effort:
                # The summarized thinking is what another endpoint is shown of this turn.
                out |= {
                    "thinking": {"type": "adaptive", "display": "summarized"},
                    "output_config": {"effort": effort},
                }
            if off:
                out["tool_choice"] = {"type": "none"}
            if schema:
                out["output_config"] = out.get("output_config", {}) | {
                    "format": {"type": "json_schema", "schema": schema}
                }
        case "openai-responses":
            out = {
                "model": model,
                "input": _responses_input(conv, entry),
                "stream": True,
                "store": False,
                "include": ["reasoning.encrypted_content"],
                "reasoning": {"summary": "auto"}
                | ({"effort": effort} if effort else {}),
            }
            if combined := instructions(conv):
                out["instructions"] = combined
            if "max_tokens" in entry:
                out["max_output_tokens"] = entry["max_tokens"]
            if schema:
                out["text"] = {
                    "format": {
                        "type": "json_schema",
                        "name": "reply",
                        "schema": schema,
                        "strict": True,
                    }
                }
        case "gemini-interactions":
            previous, steps = _interactions_input(conv, entry)
            generation: Body = {
                "max_output_tokens": entry.get("max_tokens", GEMINI_MAX_OUTPUT),
                "thinking_summaries": "auto",
            }
            if effort:
                generation["thinking_level"] = effort
            # Background interactions must be stored. Google does not carry the system instruction, the tools or the
            # generation settings over from the previous interaction.
            out = {
                "model": model,
                "input": steps,
                "store": True,
                "background": True,
                "stream": True,
                "generation_config": generation,
            }
            if combined := instructions(conv):
                out["system_instruction"] = combined
            if previous:
                out["previous_interaction_id"] = previous
            if schema:
                out["response_format"] = {
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": schema,
                }
    if tools:
        out["tools"] = tools
    return out
