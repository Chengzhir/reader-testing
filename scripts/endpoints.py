"""Model endpoints for the reader-testing scripts, read from one JSON config file.

The config lists readers by name. Each entry says which wire protocol to speak and where:
  - "gemini-interactions": Google's Interactions API (POST {base_url}/interactions, key in x-goog-api-key).
  - "openai-responses":    OpenAI Responses API or a relay that speaks it (POST {base_url}/responses, Bearer key).
  - "anthropic":           Anthropic Messages API or a relay that speaks it (POST {base_url}/messages, x-api-key).
Keys come from the entry ("api_key"), or from a file it names ("api_key_file"). The config is looked up at
--config, then ./reader-testing.json, then reader-testing.json next to the skill.
"""
import json
import urllib.request
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parent.parent
PROTOCOLS = ("gemini-interactions", "openai-responses", "anthropic")


class ConfigError(SystemExit):
    pass


def find_config(explicit=None):
    candidates = [Path(explicit)] if explicit else [Path.cwd() / "reader-testing.json", SKILL_DIR / "reader-testing.json"]
    for path in candidates:
        if path.is_file():
            return path
    tried = ", ".join(str(p) for p in candidates)
    raise ConfigError(f"找不到配置文件（查找过：{tried}）。复制 reader-testing.example.json 为 reader-testing.json 并填写。")


def load(explicit=None):
    path = find_config(explicit)
    config = json.loads(path.read_text(encoding="utf-8"))
    readers = config.get("readers") or {}
    if not readers:
        raise ConfigError(f"{path} 里没有 readers。")
    for name, entry in readers.items():
        if entry.get("protocol") not in PROTOCOLS:
            raise ConfigError(f"{path} 里 readers.{name}.protocol 须为 {', '.join(PROTOCOLS)} 之一。")
        for field in ("base_url", "model"):
            if not entry.get(field):
                raise ConfigError(f"{path} 里 readers.{name} 缺少 {field}。")
    return path, config


def reader(config, name):
    readers = config["readers"]
    if name not in readers:
        raise ConfigError(f"配置里没有名为 {name} 的读者，可用的有：{', '.join(readers)}。")
    entry = dict(readers[name])
    if not entry.get("api_key") and entry.get("api_key_file"):
        entry["api_key"] = Path(entry["api_key_file"]).expanduser().read_text(encoding="utf-8").strip()
    if not entry.get("api_key"):
        raise ConfigError(f"readers.{name} 缺少 api_key 或 api_key_file。")
    return entry


def opener(entry):
    # An explicit "proxy" wins; "proxy": "" or no key means a direct connection, never the environment's.
    proxy = entry.get("proxy") or ""
    handlers = {"http": proxy, "https": proxy} if proxy else {}
    return urllib.request.build_opener(urllib.request.ProxyHandler(handlers))
