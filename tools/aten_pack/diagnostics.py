"""Recognize backend diagnostics across a complete process transcript."""
import json
import re
from typing import NamedTuple


# Do not flag legitimate dispatcher symbols such as _grid_sampler_2d_cpu_fallback.
_SYMBOL = re.compile(r"\b\w+::\w+(?:\.\w+)?")
_CPU = r"(?<!\w)cpu(?!\w)"
_FALLBACK = r"(?<!\w)(?:fall(?:s|ing)?|fell)[\s-]*back(?!\w)"
_GAP = r"[\s\S]{0,512}?"
_FALLS_BACK = re.compile(
    rf"{_FALLBACK}{_GAP}{_CPU}|{_CPU}{_GAP}{_FALLBACK}|"
    r"(?<!\w)(?:cpu[_-]fallback|fallback(?:[_-]to)?[_-]cpu)(?!\w)", re.I)
_NARROW = re.compile(r"casting\s+input\s+of\s+dtype|\bdtype[_ -]narrowing\b", re.I)
_AUTOGRAD = re.compile(r"an\s+autograd\s+kernel\s+was\s+not\s+registered|missing_autograd_kernel", re.I)
_CODES = {"cpu_fallback", "fallback_cpu", "fallback_to_cpu", "fall_back_to_cpu", "fell_back_to_cpu"}
_EVENT = re.compile(
    r"^\s*(?:\[(?:[WEIF]\d+|rank\s*\d+|pid[ =:]\d+|warn(?:ing)?|error|info|debug)\b|"
    r"(?:[\w./-]+:\d+:\s*)?(?:\w*warning|warn|error|info|debug|diagnostic|fatal)\b|"
    r"INFINIOPS_VERIFIED\b|CANONICAL\b)", re.I)
# A wrapped diagnostic may have lost its indentation in a runner log.
_CONTINUATION = re.compile(
    r"^(?:\s|(?:fall(?:s|ing)?|fell|back|to|on|run|execute|the|cpu|casting|input|of|dtype|"
    r"an|autograd|kernel|was|not|registered)\b|cpu[_-]fallback\b)", re.I)
_MAX_LINES = 6
_MAX_CHARS = 1024


class _Record(NamedTuple):
    symbol: str
    fields: tuple
    cpu_fallback: bool


def diagnostic(line):
    """Separate each structured event from wrapped text and protocol data."""
    if not line.lstrip().startswith("{"):
        return line.rstrip()
    record = json.loads(line)
    if record.get("record") not in ("warning", "diagnostic"):
        return None
    fields = []
    cpu_fallback = False
    for key in ("symbol", "code", "reason_code", "message", "reason"):
        value = record.get(key, "")
        if not isinstance(value, str):
            raise ValueError(f"invalid diagnostic {key}")
        if key in ("code", "reason_code") and re.sub(r"[\s-]+", "_", value.strip().lower()) in _CODES:
            cpu_fallback = True
        fields.append(value)
    return _Record(fields[0], tuple(fields[1:]), cpu_fallback)


def _issues(fields, symbol="", cpu_fallback=False):
    # Never manufacture a warning from unrelated fields of a JSON record.
    messages = [_SYMBOL.sub("", field) for field in fields]
    symbols = [s.split(".", 1)[0] for field in (symbol, *fields) for s in _SYMBOL.findall(field)]
    if cpu_fallback or any(_FALLS_BACK.search(text) for text in messages):
        yield "CPU fallback", [s for s in symbols if s.startswith("aten::")]
    if any(_NARROW.search(text) for text in messages):
        yield "backend dtype narrowing", symbols
    if any(_AUTOGRAD.search(text) for text in messages):
        yield "missing autograd kernel", symbols


def warnings(lines):
    """Scan a bounded text continuation, stopping at each new event or process."""
    pending = ""
    count = 0
    for line in lines:
        if not line or isinstance(line, _Record):
            pending = ""
            if line:
                yield from _issues(line.fields, line.symbol, line.cpu_fallback)
            continue
        if (not pending or _EVENT.match(line) or _SYMBOL.match(line.lstrip()) or
                not _CONTINUATION.match(line) or
                count >= _MAX_LINES or len(pending) + 1 + len(line) > _MAX_CHARS):
            pending, count = "", 0
        text = pending + "\n" + line if pending else line
        found = list(_issues((text,)))
        yield from found
        pending = "" if found or len(text) >= _MAX_CHARS else text
        count += 1
