"""Model endpoints for the reader-testing scripts, read from one JSON config file.

The config lists endpoints by name. Each entry says which wire protocol to speak and where; streams.py makes the
calls through each provider's official SDK, and agy.py runs the local Antigravity CLI:
  - "gemini-interactions": Google's Interactions API, at AI Studio (base_url .../v1beta, an API key) or at Agent
                           Platform (base_url .../v1beta1/projects/<project>/locations/<location>, OAuth credentials).
  - "openai-responses":    OpenAI Responses API or a relay that speaks it.
  - "anthropic":           Anthropic Messages API or a relay that speaks it.
  - "antigravity-cli":     agy on this machine, signed in to its own account; no base_url and no key.
Keys come from the entry ("api_key"), or from a file it names ("api_key_file"). A Google entry can name an OAuth
credentials file instead ("credentials_file": the authorized_user JSON that gcloud and google_oauth.py write), as
Agent Platform's Interactions API requires. "search": false marks an endpoint that does not run the provider's own
web search (a relay that hands Anthropic's server tools back to the client, say). The config is looked up at
--config, then ./reader-testing.json, then reader-testing.json next to the skill.
"""

import json
import urllib.request
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict, cast, get_args

SKILL_DIR = Path(__file__).resolve().parent.parent

type ApiProtocol = Literal["gemini-interactions", "openai-responses", "anthropic"]
type WireProtocol = ApiProtocol | Literal["antigravity-cli"]
PROTOCOLS: tuple[str, ...] = (*get_args(ApiProtocol.__value__), "antigravity-cli")


class Entry(TypedDict):
    protocol: WireProtocol
    base_url: NotRequired[str]
    model: str
    api_key: NotRequired[str]
    api_key_file: NotRequired[str]
    credentials_file: NotRequired[str]
    effort: NotRequired[str | None]
    cache_ttl: NotRequired[Literal["5m", "1h"]]
    max_tokens: NotRequired[int]
    proxy: NotRequired[str]
    search: NotRequired[bool]


class ConfigError(SystemExit):
    pass


def find_config(explicit: str | None = None) -> Path:
    candidates = (
        [Path(explicit)]
        if explicit
        else [Path.cwd() / "reader-testing.json", SKILL_DIR / "reader-testing.json"]
    )
    for path in candidates:
        if path.is_file():
            return path
    tried = ", ".join(str(p) for p in candidates)
    raise ConfigError(
        f"找不到配置文件（查找过：{tried}）。复制 reader-testing.example.json 为 reader-testing.json 并填写。"
    )


def load(explicit: str | None = None) -> dict[str, dict[str, Any]]:
    """The endpoints of the config file, each checked for the fields its protocol needs."""
    path = find_config(explicit)
    found: dict[str, dict[str, Any]] = (
        json.loads(path.read_text()).get("endpoints") or {}
    )
    if not found:
        raise ConfigError(f"{path} 里没有 endpoints。")
    for name, entry in found.items():
        if entry.get("protocol") not in PROTOCOLS:
            raise ConfigError(
                f"{path} 里 endpoints.{name}.protocol 须为 {', '.join(PROTOCOLS)} 之一。"
            )
        for field in (
            ("model",)
            if entry["protocol"] == "antigravity-cli"
            else ("base_url", "model")
        ):
            if not entry.get(field):
                raise ConfigError(f"{path} 里 endpoints.{name} 缺少 {field}。")
        if entry.get("cache_ttl") not in (None, "5m", "1h"):
            raise ConfigError(f"{path} 里 endpoints.{name}.cache_ttl 须为 5m 或 1h。")
        if entry.get("credentials_file") and entry["protocol"] != "gemini-interactions":
            raise ConfigError(
                f"{path} 里 endpoints.{name}.credentials_file 只用于 gemini-interactions 协议。"
            )
    return found


def endpoint(
    found: dict[str, dict[str, Any]], name: str, model: str | None = None
) -> Entry:
    """The endpoint's entry; model, when given, replaces the entry's default model on the same endpoint."""
    if name not in found:
        raise ConfigError(
            f"配置里没有名为 {name} 的接口，可用的有：{', '.join(found)}。"
        )
    entry = dict(found[name]) | ({"model": model} if model else {})
    if not entry.get("api_key") and entry.get("api_key_file"):
        entry["api_key"] = Path(entry["api_key_file"]).expanduser().read_text().strip()
    if entry.get("credentials_file"):
        entry["credentials_file"] = str(Path(entry["credentials_file"]).expanduser())
    if (
        entry["protocol"] != "antigravity-cli"
        and not entry.get("api_key")
        and not entry.get("credentials_file")
    ):
        raise ConfigError(
            f"endpoints.{name} 缺少 api_key、api_key_file 或 credentials_file。"
        )
    # load() checked protocol, base_url and model; the rest of a hand-written entry is taken as written.
    return cast(Entry, entry)


def opener(
    entry: Entry, *handlers: urllib.request.BaseHandler
) -> urllib.request.OpenerDirector:
    # An explicit "proxy" wins; "proxy": "" or no key means a direct connection, never the environment's.
    proxy = entry.get("proxy") or ""
    proxies = {"http": proxy, "https": proxy} if proxy else {}
    return urllib.request.build_opener(urllib.request.ProxyHandler(proxies), *handlers)
