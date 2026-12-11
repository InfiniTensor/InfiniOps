"""Strict JSON input and exclusive evidence output."""

import json
from pathlib import Path


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def parse_json(text):
    def invalid(value):
        raise ValueError(f"Non-finite JSON value: {value}")

    return json.loads(
        text,
        object_pairs_hook=_object,
        parse_constant=invalid,
    )


def read_json(path):
    return parse_json(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(
        value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
    )
    with target.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(content + "\n")
