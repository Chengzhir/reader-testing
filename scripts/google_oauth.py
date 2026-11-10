#!/usr/bin/env python3
"""Authorize a Google reader for Agent Platform's Interactions API, which takes only OAuth.

usage: python google_oauth.py [--config PATH] <reader> <client_secret.json>

The client secret file is the one Google Cloud gives for an OAuth client of the Desktop app type. The script opens
Google's consent page in the browser, takes the authorization code on a loopback address, and writes the refresh
token to the reader's credentials_file as authorized_user JSON, the format gcloud's application-default login uses.
"""
import argparse
import base64
import hashlib
import http.server
import json
import secrets
import time
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path

import endpoints

SCOPE = "https://www.googleapis.com/auth/cloud-platform"
WAIT_SECONDS = 600


def consent(client: dict[str, str]) -> tuple[str, str, str]:
    """The authorization code from the consent page, the redirect address it came back to, and the PKCE verifier."""
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    state = secrets.token_urlsafe(16)
    query: dict[str, list[str]] = {}

    class Callback(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            got = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            if got.get("state") != [state]:
                self.send_response(404)
                self.end_headers()
                return
            query.update(got)
            self.send_response(200)
            self.send_header("content-type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write("<p>已收到授权结果，可以关闭这个页面。</p>".encode())

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Callback)
    server.timeout = 1
    redirect = f"http://127.0.0.1:{server.server_port}"
    url = client["auth_uri"] + "?" + urllib.parse.urlencode({
        "client_id": client["client_id"], "redirect_uri": redirect, "response_type": "code", "scope": SCOPE,
        "code_challenge": challenge, "code_challenge_method": "S256", "state": state,
        # A refresh token comes only with offline access, and again for a client already authorized only with consent.
        "access_type": "offline", "prompt": "consent",
    })
    print(f"在浏览器里打开授权页面（没有自动打开时，手动访问这个地址）：\n{url}", flush=True)
    webbrowser.open(url)
    deadline = time.time() + WAIT_SECONDS
    while not query and time.time() < deadline:
        server.handle_request()
    if not query:
        raise SystemExit(f"{WAIT_SECONDS} 秒内没有收到授权结果。")
    if "error" in query:
        raise SystemExit(f"授权没有完成：{query['error'][0]}。应用处于测试状态时，所用的 Google 账号要先加为测试用户。")
    return query["code"][0], redirect, verifier


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config")
    parser.add_argument("reader")
    parser.add_argument("client_secret")
    args = parser.parse_args()
    entry = endpoints.reader(endpoints.load(args.config), args.reader)
    if not (credentials_file := entry.get("credentials_file")):
        raise SystemExit(f"readers.{args.reader} 没有 credentials_file，不知道把凭据写到哪里。")
    secret = json.loads(Path(args.client_secret).read_text(encoding="utf-8"))
    if "installed" not in secret:
        raise SystemExit(f"{args.client_secret} 不是桌面应用类型的 OAuth 客户端。")
    client: dict[str, str] = secret["installed"]
    code, redirect, verifier = consent(client)
    form = urllib.parse.urlencode({
        "code": code, "client_id": client["client_id"], "client_secret": client["client_secret"],
        "redirect_uri": redirect, "grant_type": "authorization_code", "code_verifier": verifier,
    }).encode()
    with endpoints.opener(entry).open(urllib.request.Request(client["token_uri"], form), timeout=60) as response:
        granted = json.load(response)
    target = Path(credentials_file).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"type": "authorized_user", "client_id": client["client_id"],
                                  "client_secret": client["client_secret"], "refresh_token": granted["refresh_token"]}, indent=2), encoding="utf-8")
    print(f"凭据已写入 {target}。")
    if lifetime := granted.get("refresh_token_expires_in"):
        print(f"这个刷新令牌 {round(lifetime / 86400)} 天后失效（应用处于测试状态）；把应用发布为正式状态后重新授权，就没有这个期限。")


if __name__ == "__main__":
    main()
