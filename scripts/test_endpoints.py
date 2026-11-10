import io
import json
import tempfile
import unittest
import urllib.error
from email.message import Message
from pathlib import Path
from typing import Any, cast
from unittest import mock

import endpoints
import models
from endpoints import Entry


class Response(io.BytesIO):
    def __enter__(self) -> "Response":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class Opener:
    """Stands in for endpoints.opener(): answers each token request with the next of its responses."""

    def __init__(self, *responses: dict[str, Any] | urllib.error.HTTPError) -> None:
        self.responses = list(responses)
        self.forms: list[bytes] = []

    def open(self, request: Any, timeout: float) -> Response:
        self.forms.append(request.data)
        response = self.responses.pop(0)
        if isinstance(response, urllib.error.HTTPError):
            raise response
        return Response(json.dumps(response).encode())


class CredentialsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "adc.json"
        self.path.write_text(json.dumps({"type": "authorized_user", "client_id": "cid", "client_secret": "cs", "refresh_token": "rt"}))
        self.entry = cast(Entry, {"protocol": "gemini-interactions", "base_url": "http://x", "model": "m", "credentials_file": str(self.path)})
        endpoints._tokens.clear()  # pyright: ignore[reportPrivateUsage]

    def tearDown(self) -> None:
        self.dir.cleanup()

    def token(self, opener: Opener, now: float) -> str:
        with mock.patch.object(endpoints, "opener", return_value=opener), mock.patch.object(endpoints.time, "time", return_value=now):
            return endpoints.access_token(self.entry, str(self.path))

    def test_a_token_is_reused_until_five_minutes_before_it_expires(self) -> None:
        opener = Opener({"access_token": "a", "expires_in": 3600}, {"access_token": "b", "expires_in": 3600})
        self.assertEqual([self.token(opener, 0), self.token(opener, 3299), self.token(opener, 3301)], ["a", "a", "b"])
        self.assertIn(b"refresh_token=rt", opener.forms[0])

    def test_a_revoked_refresh_token_asks_for_authorization_again(self) -> None:
        revoked = urllib.error.HTTPError("u", 400, "Bad Request", Message(), io.BytesIO(b'{"error":"invalid_grant"}'))
        with self.assertRaises(endpoints.ConfigError) as caught:
            self.token(Opener(revoked), 0)
        self.assertIn("google_oauth.py", str(caught.exception.code))

    def test_a_reader_with_credentials_sends_a_bearer_token_and_no_key(self) -> None:
        with mock.patch.object(models, "access_token", return_value="tok"):
            _, headers, _ = models._wire(self.entry)  # pyright: ignore[reportPrivateUsage]
        self.assertEqual(headers, {"authorization": "Bearer tok"})

    def test_credentials_stand_in_for_a_key_only_for_google_protocols(self) -> None:
        config = Path(self.dir.name) / "reader-testing.json"
        readers = {"g": {"protocol": "gemini-interactions", "base_url": "u", "model": "m", "credentials_file": str(self.path)}}
        config.write_text(json.dumps({"readers": readers}))
        self.assertEqual(endpoints.reader(endpoints.load(str(config)), "g").get("credentials_file"), str(self.path))
        config.write_text(json.dumps({"readers": {"o": {**readers["g"], "protocol": "openai-responses"}}}))
        with self.assertRaises(endpoints.ConfigError):
            endpoints.load(str(config))


if __name__ == "__main__":
    unittest.main()
