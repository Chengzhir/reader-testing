"""Conversations with the models of the config; streams.py, agy.py and claude_cli.py make the requests.

A conversation is a system instruction and a list of turns. Each turn the model answered keeps, beside its text and its
readable thinking, the model's own output as the endpoint returned it: Claude's content blocks (thinking with its
signature), the Responses API's output items (encrypted reasoning, search calls, messages), Gemini's interaction id,
or the session a CLI backend keeps (agy conversation id or Claude Code CLI session id). The endpoint that produced a
turn gets that output back with later requests, whatever model, instruction or search setting they use, and decides
itself what of it the model reads; Gemini goes on from the latest interaction of the endpoint, and a CLI backend from
the session of its latest answer. Turns from another endpoint, and turns whose signature or encrypted content the
endpoint rejected, go with their readable thinking before the answer: in an unsigned thinking block for Claude (or
without the thinking block if the endpoint rejects unsigned thinking blocks as well), in a <thinking> tag for GPT, as
an unsigned thought step for Gemini, and in a transcript ahead of the turn for CLI backends.
"""

import base64
import hashlib
import json
import mimetypes
import shutil
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict, cast

import agy
import claude_cli
import streams
from endpoints import ApiProtocol, Entry
from replies import (
    BACKOFF,
    Body,
    Citation,
    Gone,
    Reply,
    Retryable,
    Unverified,
    Usage,
)


@dataclass(frozen=True, slots=True)
class Media:
    """A file the model reads as it is: as text when its bytes are UTF-8, whatever its extension, otherwise inline with
    the MIME type its extension gives."""

    path: str
    mime: str

    @classmethod
    def of(cls, path: str | Path) -> Media:
        if _utf8(Path(path).read_bytes()) is not None:
            return cls(str(path), "text/plain")
        mime = mimetypes.guess_type(path)[0]
        if not mime:
            raise ValueError(f"无法从扩展名判断 {path} 的文件类型")
        return cls(str(path), mime)


def stored(media: Media, store: Path) -> Media:
    """A copy of media under a content-hashed folder keeping its filename, so saved turns read the bytes as sent."""
    source = Path(media.path)
    target = store / hashlib.sha256(source.read_bytes()).hexdigest()[:16] / source.name
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    return Media(str(target.resolve()), media.mime)


type Piece = str | Media
# A piece of a user turn, and whether a cache breakpoint closes it (Claude only).
type Segment = tuple[Piece, bool]

# The largest max_output_tokens Google accepts for Gemini 4.
GEMINI_MAX_OUTPUT = 1_048_576
ANTHROPIC_MAX_OUTPUT = 64_000
# A search turn the server paused is continued at most this many times.
PAUSES = 5


class Origin(TypedDict):
    """The endpoint that produced an answer, which alone can read its raw output; model is kept for the record."""

    protocol: str
    base_url: str
    model: str


class Turn(TypedDict):
    role: Literal["user", "assistant"]
    text: str
    files: NotRequired[list[str]]
    # User turns: the pieces of the turn, each a text or a file, and whether a cache breakpoint closes it (Claude).
    segments: NotRequired[list[dict[str, Any]]]
    # User turns: an instruction added from this turn on, after the conversation's own system instruction.
    system: NotRequired[str]
    # Assistant turns.
    origin: NotRequired[Origin]
    thinking: NotRequired[str]
    raw: NotRequired[list[dict[str, Any]]]
    interaction_id: NotRequired[str]
    # The endpoint could not verify what it was handed back of this turn; the turn goes without its signature or
    # encrypted content from then on, or without its thinking block if the endpoint rejects unsigned thinking blocks.
    as_text: NotRequired[bool]
    drop_thinking: NotRequired[bool]
    usage: NotRequired[list[Usage]]


@dataclass(slots=True)
class Conversation:
    """A system instruction and turns; turns alternate user and assistant, a user turn last when sent. endpoint and
    model name the config entry the conversation is held with, so a later turn can go on with the same.
    """

    system: str = ""
    turns: list[Turn] = field(default_factory=lambda: list[Turn]())
    endpoint: str = ""
    model: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "system": self.system,
            "endpoint": self.endpoint,
            "model": self.model,
            "turns": self.turns,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Conversation:
        return cls(
            data.get("system", ""),
            cast(list[Turn], data.get("turns", [])),
            data.get("endpoint", ""),
            data.get("model", ""),
        )

    @classmethod
    def load(cls, path: Path) -> Conversation:
        return cls.from_json(json.loads(path.read_text()))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), ensure_ascii=False, indent=1))


def user_turn(segments: Sequence[Segment], system: str = "") -> Turn:
    """A user turn from text and files; the text of the turn is what a model shown it as text reads. system is an
    instruction that applies from this turn on."""
    pieces: list[dict[str, Any]] = [
        {"text": p} if isinstance(p, str) else {"file": p.path} for p, _ in segments
    ]
    for piece, (_, cached) in zip(pieces, segments):
        if cached:
            piece["cache"] = True
    text = "".join(p for p, _ in segments if isinstance(p, str))
    turn: Turn = {"role": "user", "text": text, "segments": pieces}
    if system:
        turn["system"] = system
    return turn


def _segments(turn: Turn) -> list[Segment]:
    if "segments" in turn:
        return [
            ((s["text"] if "text" in s else Media.of(s["file"])), bool(s.get("cache")))
            for s in turn["segments"]
        ]
    return [
        (turn["text"], False),
        *((Media.of(f), False) for f in turn.get("files", [])),
    ]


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
    if (text := _utf8(raw)) is not None:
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


def _utf8(raw: bytes) -> str | None:
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return None


def merged(segments: Iterable[Segment]) -> list[Segment]:
    """Adjacent text segments joined into one; a cached segment still ends where it ended."""
    out: list[Segment] = []
    for piece, cached in segments:
        match out:
            case [*_, (str(text), False)] if isinstance(piece, str):
                out[-1] = (text + piece, cached)
            case _:
                out.append((piece, cached))
    return out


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


def locator(entry: Entry) -> str:
    """Where the endpoint lives: an HTTP base URL, an ssh://<destination> host, or '' for a local CLI."""
    if ssh := entry.get("ssh"):
        return f"ssh://{ssh}"
    return entry.get("base_url", "")


def origin(entry: Entry) -> Origin:
    return {
        "protocol": entry["protocol"],
        "base_url": locator(entry),
        "model": entry["model"],
    }


def _same_endpoint(turn: Turn, entry: Entry) -> bool:
    """Whether the answer came from the endpoint the request goes to, which reads its output unless it has rejected it.
    Entries sharing a CLI protocol and host (local or the same ssh destination) share that CLI's session store.
    """
    made = turn.get("origin")
    return (
        made is not None
        and made["protocol"] == entry["protocol"]
        and made["base_url"] == locator(entry)
        and not turn.get("as_text")
    )


def _as_text(turn: Turn) -> str:
    """An answer for GPT when it cannot read the turn's raw output: the thinking in a <thinking> tag, then the answer."""
    thinking = turn.get("thinking", "")
    return (
        f"<thinking>\n{thinking}\n</thinking>\n\n{turn['text']}"
        if thinking
        else turn["text"]
    )


def _anthropic_unsigned(turn: Turn) -> list[Body]:
    """An answer for Claude without a signature: an unsigned thinking block (unless dropped), then the text."""
    thinking = "" if turn.get("drop_thinking") else turn.get("thinking", "")
    blocks: list[Body] = (
        [{"type": "thinking", "thinking": thinking}] if thinking else []
    )
    if turn["text"] or not blocks:
        blocks.append({"type": "text", "text": turn["text"]})
    return blocks


def _instructions(conv: Conversation) -> str:
    """The system instruction and every instruction a user turn has added, for an endpoint that takes one instruction."""
    return "\n\n".join(
        s
        for s in [
            conv.system,
            *(t.get("system", "") for t in conv.turns if t["role"] == "user"),
        ]
        if s
    )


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
            replay = _same_endpoint(turn, entry) and bool(raw)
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
            for piece, cached in _segments(turn)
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
            if _same_endpoint(turn, entry) and (raw := turn.get("raw")):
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
            for piece, _ in merged((p, False) for p, _ in _segments(turn))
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
            and _same_endpoint(turn, entry)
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
                    for piece, _ in merged((p, False) for p, _ in _segments(turn))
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


# What leads a message to a CLI backend that carries earlier turns or added instructions: the earlier turns of a new
# session, or the turns after the latest answer of a continued one; how to answer; the added instructions.
CLI_EARLIER = "<history> 中是此前的对话记录，仅作背景；"
CLI_LATER = "<history> 中补充了你上一次回答之后的对话记录，仅作背景；"
CLI_ANSWER = "请只针对 <current_turn> 中的内容作答，不要在回答中使用这些标签。"
CLI_ADDED = "<additional_instructions> 中是自本轮起生效的追加指令，请一并遵循"


@dataclass(frozen=True, slots=True)
class _Hosted:
    """The CLI-agnostic view of one turn for a backend that keeps its own session: the latest saved session record of
    this endpoint (or None for a new session), the system instruction for a new session, and the turn's pieces with any
    intervening history and added instructions framed ahead of it."""

    held: dict[str, Any] | None
    instruction: str
    message: list[Piece]


def _turn_pieces(turn: Turn) -> list[Piece]:
    return [piece for piece, _ in _segments(turn)]


def _cli_message(
    history: Sequence[Turn], current: Turn, added: str, later: bool
) -> list[Piece]:
    """The turn for a CLI backend: as it is, or framed after the earlier turns and the added instruction it goes with."""
    if not history and not added:
        return _turn_pieces(current)
    if history:
        lead = f"{CLI_LATER if later else CLI_EARLIER}{CLI_ANSWER}\n" + (
            f"{CLI_ADDED}。\n" if added else ""
        )
    else:
        lead = f"{CLI_ADDED}；{CLI_ANSWER}\n"
    out: list[Piece] = [lead, "\n"]
    if history:
        out.append("<history>\n")
        for n, turn in enumerate(history):
            if turn["role"] == "user":
                out += [
                    f'<turn index="{n // 2 + 1}">\n<user>\n',
                    *_turn_pieces(turn),
                    "\n</user>\n",
                ]
            else:
                thinking = (
                    f"<thinking>\n{thought}\n</thinking>\n"
                    if (thought := turn.get("thinking"))
                    else ""
                )
                out.append(
                    f"<your_response>\n{thinking}{turn['text']}\n</your_response>\n</turn>\n"
                )
        out.append("</history>\n\n")
    if added:
        out.append(
            f"<additional_instructions>\n{added}\n</additional_instructions>\n\n"
        )
    return [*out, "<current_turn>\n", *_turn_pieces(current), "\n</current_turn>"]


def _hosted(entry: Entry, conv: Conversation) -> _Hosted:
    """Splits a conversation at the endpoint's latest reusable answer for a CLI backend that keeps its own session."""
    *earlier, current = conv.turns
    reusable = [
        (i, raw)
        for i, t in enumerate(earlier)
        if t["role"] == "assistant"
        and _same_endpoint(t, entry)
        and (raw := t.get("raw"))
    ]
    if not reusable:
        return _Hosted(
            None,
            _instructions(conv),
            _cli_message(earlier, current, "", later=False),
        )
    last, raw = reusable[-1]
    held: dict[str, Any] = raw[0]
    later = earlier[last + 1 :]
    added = "\n\n".join(
        s
        for t in [*later, current]
        if t["role"] == "user" and (s := t.get("system", ""))
    )
    return _Hosted(held, "", _cli_message(later, current, added, later=True))


def _agy_pieces(pieces: Sequence[Piece]) -> list[agy.Piece]:
    """Pieces as agy takes them: text, with a file of UTF-8 text as its text and any other file as a path to open."""
    out: list[agy.Piece] = []
    for piece in pieces:
        if isinstance(piece, str):
            out.append(piece)
        elif (text := _utf8(Path(piece.path).read_bytes())) is not None:
            out.append(text)
        else:
            out.append(Path(piece.path))
    return out


def agy_request(
    entry: Entry, conv: Conversation, search: bool, schema: Body | None
) -> agy.Request:
    """The last user turn for agy. A conversation keeps the tools it was created with, so a new one gets search
    whenever the endpoint can search, and finish when its first turn asks for a schema; a turn that needs a tool its
    conversation lacks is an error, since a new conversation in its place would not have what the provider has cached
    of the old one."""
    searchable = entry.get("search", True)
    hosted = _hosted(entry, conv)
    pieces = _agy_pieces(hosted.message)
    if hosted.held is None:
        return agy.Request(
            None,
            hosted.instruction,
            agy.tools(searchable, schema is not None),
            pieces,
            schema,
        )
    if missing := [
        tool
        for tool in agy.tools(search and searchable, schema is not None)
        if tool not in hosted.held["tools"]
    ]:
        raise RuntimeError(
            f"本轮需要 {'、'.join(missing)} 工具，但 agy 对话 {hosted.held['conversation_id']} 创建时未启用上述工具；"
            "agy 对话的工具在创建时确定，请新建对话重新开始。"
        )
    return agy.Request(
        hosted.held["conversation_id"],
        "",
        tuple(hosted.held["tools"]),
        pieces,
        schema,
    )


def claude_cli_request(
    entry: Entry, conv: Conversation, search: bool, schema: Body | None
) -> claude_cli.Request:
    """The last user turn for Claude Code CLI: inline Anthropic content blocks and per-turn web search toggle."""
    hosted = _hosted(entry, conv)
    content = [
        part(piece, "anthropic")
        for piece, _ in merged((p, False) for p in hosted.message)
    ]
    return claude_cli.Request(
        hosted.held["session_id"] if hosted.held is not None else None,
        hosted.instruction,
        content,
        search and entry.get("search", True),
        schema,
    )


def body(
    entry: Entry,
    conv: Conversation,
    effort: str | None,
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
            if instructions := _instructions(conv):
                out["instructions"] = instructions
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
            if instructions := _instructions(conv):
                out["system_instruction"] = instructions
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


def mismatch(value: Any, schema: Body, where: str = "$") -> str | None:
    """Where value departs from schema, in the subset of JSON Schema the scripts write: type, properties, required,
    additionalProperties false, items and anyOf. None when it conforms."""
    if "anyOf" in schema:
        options = [mismatch(value, option, where) for option in schema["anyOf"]]
        return (
            None
            if None in options
            else f"{where} 不符合 anyOf 的任何一项（{'；'.join(o for o in options if o)}）"
        )
    kinds = schema.get("type", [])
    if isinstance(kinds, str):
        kinds = [kinds]
    if kinds and not any(_is(value, kind) for kind in kinds):
        return f"{where} 应为 {' 或 '.join(kinds)}"
    match value:
        case dict():
            fields = cast(dict[str, Any], value)
            properties: dict[str, Body] = schema.get("properties", {})
            if missing := [
                name for name in schema.get("required", []) if name not in fields
            ]:
                return f"{where} 缺少字段 {'、'.join(missing)}"
            if schema.get("additionalProperties") is False and (
                extra := [name for name in fields if name not in properties]
            ):
                return f"{where} 多出字段 {'、'.join(extra)}"
            return next(
                (
                    m
                    for name, item in fields.items()
                    if name in properties
                    and (m := mismatch(item, properties[name], f"{where}.{name}"))
                ),
                None,
            )
        case list() if "items" in schema:
            return next(
                (
                    m
                    for i, item in enumerate(cast(list[Any], value))
                    if (m := mismatch(item, schema["items"], f"{where}[{i}]"))
                ),
                None,
            )
        case _:
            return None


def _is(value: Any, kind: str) -> bool:
    match kind:
        case "object":
            return isinstance(value, dict)
        case "array":
            return isinstance(value, list)
        case "string":
            return isinstance(value, str)
        case "boolean":
            return isinstance(value, bool)
        case "integer":
            return isinstance(value, int) and not isinstance(value, bool)
        case "number":
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        case _:
            return value is None


def _conforming(reply: Reply, schema: Body) -> None:
    """Raises when an answer asked for in a schema is not JSON or departs from the schema; an endpoint that enforces the
    schema does not give such an answer, so the error names the cause and is not sent again.
    """
    try:
        problem = mismatch(json.loads(reply.text), schema)
        failure = f"回答不符合请求中的 JSON schema：{problem}" if problem else ""
    except json.JSONDecodeError as e:
        failure = f"回答不是合法的 JSON（第 {e.pos} 个字符处：{e.msg}）"
    if failure:
        raise RuntimeError(
            f"{failure}。接口可能未执行 schema；回答开头：{reply.text[:200]!r}"
        )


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
    not added to the conversation: answered() does that.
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
        _conforming(reply, schema)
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
                entry, agy_request(entry, conv, search, schema), effort, on_start
            )
        case "claude-cli":
            return claude_cli.run(
                entry,
                claude_cli_request(entry, conv, search, schema),
                effort,
                on_start,
            )
        case _:
            return streams.stream(
                entry,
                body(entry, conv, effort, search, advance, continuing, schema),
                on_start,
            )


def _has_claude_signature(turn: Turn, entry: Entry) -> bool:
    return _same_endpoint(turn, entry) and any(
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
    rebuilds the whole conversation without previous_interaction_id, and on agy in a new conversation.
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
        if t["role"] == "assistant" and _same_endpoint(t, entry)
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


def answered(conv: Conversation, entry: Entry, reply: Reply) -> Turn:
    """Adds the answer to the conversation, with what it takes to hand its output back next time."""
    turn: Turn = {
        "role": "assistant",
        "text": reply.text,
        "origin": origin(entry),
        "usage": list(reply.usage),
    }
    if reply.thinking:
        turn["thinking"] = reply.thinking
    if reply.raw:
        turn["raw"] = [dict(r) for r in reply.raw]
    if reply.interaction_id:
        turn["interaction_id"] = reply.interaction_id
    conv.turns.append(turn)
    return turn
