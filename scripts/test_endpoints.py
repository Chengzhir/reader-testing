import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import endpoints
import models


class ConfigTest(unittest.TestCase):
    def test_credentials_stand_in_for_a_key_only_for_the_google_protocol(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            config, credentials = Path(d) / "reader-testing.json", Path(d) / "adc.json"
            found = {"g": {"protocol": "gemini-interactions", "base_url": "u", "model": "m", "credentials_file": str(credentials)}}
            config.write_text(json.dumps({"endpoints": found}))
            self.assertEqual(endpoints.endpoint(endpoints.load(str(config)), "g").get("credentials_file"), str(credentials))
            config.write_text(json.dumps({"endpoints": {"o": {**found["g"], "protocol": "openai-responses"}}}))
            with self.assertRaises(endpoints.ConfigError):
                endpoints.load(str(config))

    def test_a_model_given_for_the_call_replaces_the_entry_s_default(self) -> None:
        found = {"c": {"protocol": "anthropic", "base_url": "u", "model": "m", "api_key": "k"}}
        self.assertEqual(endpoints.endpoint(found, "c", "other")["model"], "other")
        with self.assertRaisesRegex(endpoints.ConfigError, "可用的有：c"):
            endpoints.endpoint(found, "x")


class GoogleClientTest(unittest.TestCase):
    def test_an_agent_platform_url_gives_a_vertex_client_and_an_ai_studio_url_a_keyed_one(self) -> None:
        client = models._client  # pyright: ignore[reportPrivateUsage]
        client.cache_clear()
        with mock.patch.object(models.genai, "Client") as made, mock.patch.object(models.Credentials, "from_authorized_user_file", return_value="creds"):
            client("gemini-interactions", "https://aiplatform.googleapis.com/v1/projects/p/locations/global", "", "adc.json", "", 60)
            client("gemini-interactions", "https://generativelanguage.googleapis.com/v1beta", "k", "", "", 60)
        client.cache_clear()
        vertex, keyed = made.call_args_list
        self.assertEqual((vertex.kwargs["project"], vertex.kwargs["location"], vertex.kwargs["credentials"]), ("p", "global", "creds"))
        options = keyed.kwargs["http_options"]
        self.assertEqual((keyed.kwargs["api_key"], options.base_url, options.api_version), ("k", "https://generativelanguage.googleapis.com", "v1beta"))
        self.assertEqual(vertex.kwargs["http_options"].retry_options.attempts, 1)


if __name__ == "__main__":
    unittest.main()
