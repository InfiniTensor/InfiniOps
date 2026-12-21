"""Classify inference failure and malformed review output separately from CI errors."""

import json
import os
from pathlib import Path

from publish_review import _read_result, build_review


def check_result(outcome: str, result: Path, files: list, sha: str) -> str:
    if outcome != "success":
        print("Model step failed or timed out.")
        return "retry"
    try:
        build_review(_read_result(result), files, sha)
    except (ValueError, FileNotFoundError):
        print("Missing or malformed review output.")
        return "retry"
    return "valid"


if __name__ == "__main__":
    files = json.loads(Path("context/files.json").read_text())
    status = check_result(
        os.environ["OUTCOME"], Path("review.json"), files, os.environ["HEAD_SHA"]
    )
    with open(os.environ["GITHUB_OUTPUT"], "a") as stream:
        print(f"status={status}", file=stream)
