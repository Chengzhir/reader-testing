"""Model endpoints for the reader-testing scripts, read from one JSON config file.

The config lists endpoints by name. Each entry says which wire protocol to speak and where; backends/streams.py makes
HTTP calls through each provider's official SDK, backends/agy.py runs the local Antigravity CLI, and
backends/claude_cli.py runs the Claude Code CLI locally or over SSH:
  - "gemini-interactions": Google's Interactions API, at AI Studio (base_url .../v1beta, an API key) or at Agent
                           Platform (base_url .../v1beta1/projects/<project>/locations/<location>, OAuth credentials).
  - "openai-responses":    OpenAI Responses API or a relay that speaks it.
  - "anthropic":           Anthropic Messages API or a relay that speaks it.
  - "antigravity-cli":     agy on this machine, signed in to its own account; no base_url and no key.
  - "claude-cli":          Claude Code CLI locally or on a remote host via "ssh"; no base_url and no key.
Keys come from the entry ("api_key"), or from a file it names ("api_key_file"). A Google entry can name an OAuth
credentials file instead ("credentials_file": the authorized_user JSON that gcloud and google_oauth.py write), as
Agent Platform's Interactions API requires. "search": false marks an endpoint that does not run the provider's own
web search (a relay that hands Anthropic's server tools back to the client, say). The config is looked up at
--config, then ./reader-testing.json, then reader-testing.json next to the skill.
"""

import json
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, NotRequired, TypedDict, cast, get_args

SKILL_DIR = Path(__file__).resolve().parents[2]

type ApiProtocol = Literal["gemini-interactions", "openai-responses", "anthropic"]
type CliProtocol = Literal["antigravity-cli", "claude-cli"]
type WireProtocol = ApiProtocol | CliProtocol
CLI_PROTOCOLS: tuple[str, ...] = get_args(CliProtocol.__value__)
PROTOCOLS: tuple[str, ...] = (*get_args(ApiProtocol.__value__), *CLI_PROTOCOLS)
API_ONLY_FIELDS = ("base_url", "api_key", "api_key_file", "max_tokens")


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
    ssh: NotRequired[str]
    program: NotRequired[str]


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
        f"未找到配置文件（已查找：{tried}）。请复制 reader-testing.example.json 为 reader-testing.json 并填写配置。"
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
        protocol = entry.get("protocol")
        if protocol not in PROTOCOLS:
            raise ConfigError(
                f"{path} 里 endpoints.{name}.protocol 须为 {', '.join(PROTOCOLS)} 之一。"
            )
        is_cli = protocol in CLI_PROTOCOLS
        for field in ("model",) if is_cli else ("base_url", "model"):
            if not entry.get(field):
                raise ConfigError(f"{path} 里 endpoints.{name} 缺少 {field}。")
        if is_cli:
            for field in API_ONLY_FIELDS:
                if entry.get(field) is not None:
                    raise ConfigError(
                        f"{path} 里 endpoints.{name}.{field} 不能用于 {protocol} 协议。"
                    )
        if entry.get("cache_ttl") not in (None, "5m", "1h"):
            raise ConfigError(f"{path} 里 endpoints.{name}.cache_ttl 须为 5m 或 1h。")
        if entry.get("cache_ttl") is not None and protocol != "anthropic":
            raise ConfigError(
                f"{path} 里 endpoints.{name}.cache_ttl 只用于 anthropic 协议。"
            )
        if entry.get("credentials_file") and protocol != "gemini-interactions":
            raise ConfigError(
                f"{path} 里 endpoints.{name}.credentials_file 只用于 gemini-interactions 协议。"
            )
        if entry.get("ssh") and protocol != "claude-cli":
            raise ConfigError(
                f"{path} 里 endpoints.{name}.ssh 只用于 claude-cli 协议。"
            )
        if entry.get("program") and not is_cli:
            raise ConfigError(f"{path} 里 endpoints.{name}.program 只用于 CLI 协议。")
    return found


def endpoint(
    found: dict[str, dict[str, Any]], name: str, model: str | None = None
) -> Entry:
    """The endpoint's entry; model, when given, replaces the entry's default model on the same endpoint."""
    if name not in found:
        raise ConfigError(
            f"配置中不存在名为 {name} 的接口，可用的有：{', '.join(found)}。"
        )
    entry = dict(found[name]) | ({"model": model} if model else {})
    if not entry.get("api_key") and entry.get("api_key_file"):
        entry["api_key"] = Path(entry["api_key_file"]).expanduser().read_text().strip()
    if entry.get("credentials_file"):
        entry["credentials_file"] = str(Path(entry["credentials_file"]).expanduser())
    if (
        entry["protocol"] not in CLI_PROTOCOLS
        and not entry.get("api_key")
        and not entry.get("credentials_file")
    ):
        raise ConfigError(
            f"endpoints.{name} 缺少 api_key、api_key_file 或 credentials_file。"
        )
    # load() checked protocol, base_url and model; the rest of a hand-written entry is taken as written.
    return cast(Entry, entry)


def resolve_effort(requested: str | None, entry: Entry) -> str | None:
    """Resolves effective thinking effort: 'default' omits effort, otherwise CLI overrides endpoint config."""
    return None if requested == "default" else requested or entry.get("effort")


@dataclass(frozen=True, slots=True)
class EndpointCheck:
    """Static local preflight summary for one configured endpoint."""

    name: str
    protocol: str
    model: str
    effort: str | None
    status: str
    ok: bool


def inspect_endpoint(found: dict[str, dict[str, Any]], name: str) -> EndpointCheck:
    """Checks local prerequisites (credential files or local binaries) for one endpoint without making network calls."""
    raw = found[name]
    protocol = str(raw["protocol"])
    model = str(raw["model"])
    effort = cast(str | None, raw.get("effort"))
    if protocol == "antigravity-cli":
        program = str(raw.get("program") or "agy")
        found_bin = shutil.which(program)
        if found_bin:
            return EndpointCheck(
                name, protocol, model, effort, f"可执行文件存在（{found_bin}）", True
            )
        return EndpointCheck(
            name, protocol, model, effort, f"未在 PATH 中找到 {program}", False
        )
    if protocol == "claude-cli":
        if ssh_dest := raw.get("ssh"):
            found_ssh = shutil.which("ssh")
            if found_ssh:
                return EndpointCheck(
                    name,
                    protocol,
                    model,
                    effort,
                    f"本地 ssh 存在（远程主机 {ssh_dest}，远端命令未检查）",
                    True,
                )
            return EndpointCheck(
                name, protocol, model, effort, "未在 PATH 中找到 ssh", False
            )
        program = str(raw.get("program") or "claude")
        found_bin = shutil.which(program)
        if found_bin:
            return EndpointCheck(
                name, protocol, model, effort, f"可执行文件存在（{found_bin}）", True
            )
        return EndpointCheck(
            name, protocol, model, effort, f"未在 PATH 中找到 {program}", False
        )
    if raw.get("api_key"):
        return EndpointCheck(name, protocol, model, effort, "已配置内联 api_key", True)
    if key_file := raw.get("api_key_file"):
        path = Path(str(key_file)).expanduser()
        if not path.is_file():
            return EndpointCheck(
                name, protocol, model, effort, f"密钥文件缺失（{path}）", False
            )
        if not path.read_text().strip():
            return EndpointCheck(
                name, protocol, model, effort, f"密钥文件为空（{path}）", False
            )
        return EndpointCheck(
            name, protocol, model, effort, f"密钥文件存在（{path}）", True
        )
    if cred_file := raw.get("credentials_file"):
        path = Path(str(cred_file)).expanduser()
        if not path.is_file():
            return EndpointCheck(
                name, protocol, model, effort, f"凭据文件缺失（{path}）", False
            )
        return EndpointCheck(
            name, protocol, model, effort, f"凭据文件存在（{path}）", True
        )
    return EndpointCheck(
        name,
        protocol,
        model,
        effort,
        "缺少 api_key、api_key_file 或 credentials_file",
        False,
    )


def opener(
    entry: Entry, *handlers: urllib.request.BaseHandler
) -> urllib.request.OpenerDirector:
    # An explicit "proxy" wins; "proxy": "" or no key means a direct connection, never the environment's.
    proxy = entry.get("proxy") or ""
    proxies = {"http": proxy, "https": proxy} if proxy else {}
    return urllib.request.build_opener(urllib.request.ProxyHandler(proxies), *handlers)
