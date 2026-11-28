#!/usr/bin/env python3
# /// script
# requires-python = ">=3.15"
# dependencies = ["google-auth-oauthlib>=1.5"]
# ///
"""Authorize a Google endpoint for Agent Platform's Interactions API, which takes only OAuth.

usage: uv run scripts/google_oauth.py [--config PATH] <endpoint> <client_secret.json>

The client secret file is the one Google Cloud gives for an OAuth client of the Desktop app type. The script opens
Google's consent page in the browser and writes the endpoint's credentials_file as authorized_user JSON, the format
gcloud's application-default login writes.
"""

# google-auth-oauthlib and requests-oauthlib ship no type information.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false
import argparse
import json
from pathlib import Path

from google_auth_oauthlib.flow import InstalledAppFlow

from reader_testing import endpoints

SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config")
    parser.add_argument("endpoint")
    parser.add_argument("client_secret")
    args = parser.parse_args()
    entry = endpoints.endpoint(endpoints.load(args.config), args.endpoint)
    if not (credentials_file := entry.get("credentials_file")):
        raise SystemExit(
            f"endpoints.{args.endpoint} 未配置 credentials_file，请先在该接口条目中填写 credentials_file。"
        )
    if "installed" not in json.loads(Path(args.client_secret).read_text()):
        raise SystemExit(f"{args.client_secret} 不是桌面应用类型的 OAuth 客户端。")
    flow = InstalledAppFlow.from_client_secrets_file(args.client_secret, SCOPES)
    # The code is exchanged the way the endpoint's requests go: through its proxy, never the environment's.
    flow.oauth2session.trust_env = False
    if proxy := entry.get("proxy"):
        flow.oauth2session.proxies = {"http": proxy, "https": proxy}
    credentials = flow.run_local_server(
        port=0,
        authorization_prompt_message="正在浏览器中打开授权页面；若浏览器未打开，请手动访问以下地址：\n{url}",
        success_message="已收到授权结果，可以关闭这个页面。",
        # A refresh token comes only with offline access, and again for a client already authorized only with consent.
        access_type="offline",
        prompt="consent",
    )
    target = Path(credentials_file).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    # Google's libraries for other languages tell credential files apart by the type field.
    target.write_text(
        json.dumps(
            json.loads(credentials.to_json()) | {"type": "authorized_user"}, indent=2
        )
    )
    print(f"凭据已写入 {target}。")
    if lifetime := flow.oauth2session.token.get("refresh_token_expires_in"):
        print(
            f"该刷新令牌将于 {round(lifetime / 86400)} 天后失效（应用当前处于测试状态）；将应用发布为正式状态后重新授权，新签发的刷新令牌没有这一期限。"
        )


if __name__ == "__main__":
    main()
