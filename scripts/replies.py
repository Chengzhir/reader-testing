"""Shared response types, error hierarchy and retry constants across all HTTP and CLI backends."""

from dataclasses import dataclass
from typing import Any

type Event = dict[str, Any]
type Usage = dict[str, Any]
type Body = dict[str, Any]

RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504, 529})
# Seconds to wait before each retry: either resending a failed request, or reconnecting to a background interaction
# after a connection yielded no new event.
BACKOFF = (10, 20, 40, 80, 160)


class Retryable(Exception):
    """The exchange failed in a way the same request can get past: the connection, a gateway, a cut stream, capacity."""


class Truncated(RuntimeError):
    """The model stopped at the output limit, most often with its thinking; the same request tends to stop there again."""

    def __init__(self, detail: str) -> None:
        super().__init__(
            f"回答在输出上限处中断（{detail}），没有得到完整的回答。思考用掉了大部分输出时，用 --effort 调低推理强度后重发。"
        )


class Gone(Exception):
    """The state a request continues from is no longer kept: an interaction at Google, a session in a CLI backend."""


class Unverified(RuntimeError):
    """The endpoint cannot verify a signature or an encrypted reasoning item the request handed back. where names the
    rejected part: Claude's message index, the id of a Responses item, or None for Gemini's server-side state.
    """

    def __init__(self, detail: str, where: int | str | None) -> None:
        super().__init__(detail)
        self.where = where


@dataclass(frozen=True, slots=True)
class Citation:
    """A source the model cited; end is the character offset into Reply.text where the cited passage ends."""

    end: int
    url: str
    title: str


@dataclass(frozen=True, slots=True)
class Reply:
    text: str
    # One usage dict per underlying API/CLI call (a paused turn that continued holds several).
    usage: tuple[Usage, ...]
    refusal: str | None = None
    interaction_id: str | None = None
    searches: int = 0
    citations: tuple[Citation, ...] = ()
    # The provider's own output, handed back with later turns: content blocks, output items, or CLI session metadata.
    raw: tuple[dict[str, Any], ...] = ()
    paused: bool = False
    # The readable thinking (Claude's summarized thinking, a reasoning summary, Gemini's thought summaries).
    thinking: str = ""
