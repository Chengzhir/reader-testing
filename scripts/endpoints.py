"""Model endpoints for the reader-testing scripts, read from one JSON config file.

The config lists readers by name. Each entry says which wire protocol to speak and where:
  - "gemini-interactions": Google's Interactions API (POST {base_url}/interactions, key in x-goog-api-key).
  - "gemini-generate":     generateContent on Google's Agent Platform, which takes API keys where its Interactions
                           API does not (POST {base_url}/publishers/google/models/{model}:streamGenerateContent).
  - "openai-responses":    OpenAI Responses API or a relay that speaks it (POST {base_url}/responses, Bearer key).
  - "anthropic":           Anthropic Messages API or a relay that speaks it (POST {base_url}/messages, x-api-key).
Keys come from the entry ("api_key"), or from a file it names ("api_key_file"). The config is looked up at
--config, then ./reader-testing.json, then reader-testing.json next to the skill.
"""
import json
import urllib.request
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict, cast, get_args

SKILL_DIR = Path(__file__).resolve().parent.parent

type WireProtocol = Literal["gemini-interactions", "gemini-generate", "openai-responses", "anthropic"]
PROTOCOLS: tuple[str, ...] = get_args(WireProtocol.__value__)


class Entry(TypedDict):
    protocol: WireProtocol
    base_url: str
    model: str
    api_key: str
    api_key_file: NotRequired[str]
    effort: NotRequired[str | None]
    chat_effort: NotRequired[str]
    cache_ttl: NotRequired[Literal["5m", "1h"]]
    max_tokens: NotRequired[int]
    prompt: NotRequired[str]
    proxy: NotRequired[str]


class ConfigError(SystemExit):
    pass


def find_config(explicit: str | None = None) -> Path:
    candidates = [Path(explicit)] if explicit else [Path.cwd() / "reader-testing.json", SKILL_DIR / "reader-testing.json"]
    for path in candidates:
        if path.is_file():
            return path
    tried = ", ".join(str(p) for p in candidates)
    raise ConfigError(f"找不到配置文件（查找过：{tried}）。复制 reader-testing.example.json 为 reader-testing.json 并填写。")


def load(explicit: str | None = None) -> dict[str, dict[str, Any]]:
    """The readers of the config file, each checked for the fields every protocol needs."""
    path = find_config(explicit)
    readers: dict[str, dict[str, Any]] = json.loads(path.read_text()).get("readers") or {}
    if not readers:
        raise ConfigError(f"{path} 里没有 readers。")
    for name, entry in readers.items():
        if entry.get("protocol") not in PROTOCOLS:
            raise ConfigError(f"{path} 里 readers.{name}.protocol 须为 {', '.join(PROTOCOLS)} 之一。")
        for field in ("base_url", "model"):
            if not entry.get(field):
                raise ConfigError(f"{path} 里 readers.{name} 缺少 {field}。")
        if entry.get("cache_ttl") not in (None, "5m", "1h"):
            raise ConfigError(f"{path} 里 readers.{name}.cache_ttl 须为 5m 或 1h。")
    return readers


def reader(readers: dict[str, dict[str, Any]], name: str) -> Entry:
    if name not in readers:
        raise ConfigError(f"配置里没有名为 {name} 的读者，可用的有：{', '.join(readers)}。")
    entry = dict(readers[name])
    if not entry.get("api_key") and entry.get("api_key_file"):
        entry["api_key"] = Path(entry["api_key_file"]).expanduser().read_text().strip()
    if not entry.get("api_key"):
        raise ConfigError(f"readers.{name} 缺少 api_key 或 api_key_file。")
    # load() checked protocol, base_url and model; the rest of a hand-written entry is taken as written.
    return cast(Entry, entry)


def opener(entry: Entry, *handlers: urllib.request.BaseHandler) -> urllib.request.OpenerDirector:
    # An explicit "proxy" wins; "proxy": "" or no key means a direct connection, never the environment's.
    proxy = entry.get("proxy") or ""
    proxies = {"http": proxy, "https": proxy} if proxy else {}
    return urllib.request.build_opener(urllib.request.ProxyHandler(proxies), *handlers)
