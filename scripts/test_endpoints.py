import json
import tempfile
import unittest
from pathlib import Path

import endpoints


class ConfigTest(unittest.TestCase):
    def test_credentials_stand_in_for_a_key_only_for_the_google_protocol(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            config, credentials = Path(d) / "reader-testing.json", Path(d) / "adc.json"
            found = {
                "g": {
                    "protocol": "gemini-interactions",
                    "base_url": "u",
                    "model": "m",
                    "credentials_file": str(credentials),
                }
            }
            config.write_text(json.dumps({"endpoints": found}))
            self.assertEqual(
                endpoints.endpoint(endpoints.load(str(config)), "g").get(
                    "credentials_file"
                ),
                str(credentials),
            )
            config.write_text(
                json.dumps(
                    {"endpoints": {"o": {**found["g"], "protocol": "openai-responses"}}}
                )
            )
            with self.assertRaises(endpoints.ConfigError):
                endpoints.load(str(config))

    def test_cli_entries_need_neither_an_address_nor_a_key_and_reject_api_only_fields(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as d:
            config = Path(d) / "reader-testing.json"
            config.write_text(
                json.dumps(
                    {
                        "endpoints": {
                            "a": {
                                "protocol": "antigravity-cli",
                                "model": "m",
                                "proxy": "http://127.0.0.1:10808",
                            },
                            "c": {
                                "protocol": "claude-cli",
                                "ssh": "devbox",
                                "program": "/usr/local/bin/claude",
                                "model": "claude-opus-5-5",
                            },
                        }
                    }
                )
            )
            found = endpoints.load(str(config))
            self.assertEqual(endpoints.endpoint(found, "a")["model"], "m")
            self.assertEqual(endpoints.endpoint(found, "c").get("ssh"), "devbox")
            for bad, pattern in (
                (
                    {"protocol": "openai-responses", "model": "m", "api_key": "k"},
                    "base_url",
                ),
                (
                    {"protocol": "claude-cli", "model": "m", "base_url": "http://x"},
                    "base_url",
                ),
                (
                    {"protocol": "claude-cli", "model": "m", "api_key": "k"},
                    "api_key",
                ),
                (
                    {"protocol": "claude-cli", "model": "m", "cache_ttl": "1h"},
                    "cache_ttl",
                ),
                (
                    {"protocol": "antigravity-cli", "model": "m", "ssh": "devbox"},
                    "ssh",
                ),
                (
                    {"protocol": "claude-cli", "model": "m", "ssh": ""},
                    "ssh",
                ),
                (
                    {
                        "protocol": "anthropic",
                        "base_url": "http://x",
                        "model": "m",
                        "api_key": "k",
                        "program": "claude",
                    },
                    "program",
                ),
            ):
                config.write_text(json.dumps({"endpoints": {"x": bad}}))
                with self.assertRaisesRegex(endpoints.ConfigError, pattern):
                    endpoints.load(str(config))

    def test_a_model_given_for_the_call_replaces_the_entry_s_default(self) -> None:
        found = {
            "c": {
                "protocol": "anthropic",
                "base_url": "u",
                "model": "m",
                "api_key": "k",
            }
        }
        self.assertEqual(endpoints.endpoint(found, "c", "other")["model"], "other")
        with self.assertRaisesRegex(endpoints.ConfigError, "可用的有：c"):
            endpoints.endpoint(found, "x")


if __name__ == "__main__":
    unittest.main()
