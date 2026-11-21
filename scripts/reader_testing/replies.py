"""Reply data structures, shared error types, and retry constants used across HTTP and CLI backends.

This module has no third-party imports so CLI backends and callers do not pull in HTTP SDKs.
"""

from dataclasses import dataclass
from typing import Any

type Event = dict[str, Any]
type Usage = dict[str, Any]
type Body = dict[str, Any]

# Status codes a relay or provider may not return on a second try; others fail at once.
RETRY_STATUSES = {408, 429, 500, 502, 503, 504, 520, 522, 524, 529}
# Seconds to wait before each retry (five retries, 10s doubling to 160s).
BACKOFF = (10, 20, 40, 80, 160)


class Retryable(RuntimeError):
    """A transient failure: a cut stream, a connection error, or a status in RETRY_STATUSES."""


class Truncated(RuntimeError):
    """The answer stopped at the output token limit; sending the same request again stops at the same place."""


class Gone(RuntimeError):
    """The server no longer holds the interaction or CLI session the request named."""


class Unverified(RuntimeError):
    """The endpoint rejected a signature or encrypted item handed back from an earlier turn."""

    def __init__(self, message: str, where: int | str | None) -> None:
        super().__init__(message)
        self.where = where


@dataclass(frozen=True, slots=True)
class Citation:
    """A source the model cited for a passage ending at character offset end in Reply.text."""

    end: int
    url: str
    title: str


@dataclass(frozen=True, slots=True)
class Reply:
    """An answer from any backend. usage holds one usage dict per underlying API/CLI call (more than one when a
    paused turn is continued). raw holds the provider-native items or CLI session metadata saved for replay.
    """

    text: str
    usage: tuple[Usage, ...]
    refusal: str | None = None
    interaction_id: str | None = None
    searches: int = 0
    citations: tuple[Citation, ...] = ()
    raw: tuple[dict[str, Any], ...] = ()
    paused: bool = False
    thinking: str = ""
