"""Shared CLI option registration, effort resolution, and retry logging for entry scripts."""

import argparse
import sys

from reader_testing.endpoints import Entry


def add_model_args(
    parser: argparse.ArgumentParser,
    *,
    endpoint_required: bool,
    endpoint_help: str,
    model_help: str,
    effort_help: str,
) -> None:
    parser.add_argument("--endpoint", required=endpoint_required, help=endpoint_help)
    parser.add_argument("--model", help=model_help)
    parser.add_argument(
        "--config",
        help="配置文件路径；未指定时依次查找当前目录与技能目录下的 reader-testing.json",
    )
    parser.add_argument("--effort", help=effort_help)


def resolve_effort(requested: str | None, entry: Entry) -> str | None:
    """Resolves effective thinking effort: 'default' omits effort, otherwise CLI overrides endpoint config."""
    return None if requested == "default" else requested or entry.get("effort")


def log_retry(attempt: int, error: Exception) -> None:
    print(f"[retry {attempt}: {error}]", file=sys.stderr, flush=True)
