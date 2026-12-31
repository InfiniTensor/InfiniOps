"""Recognize backend diagnostics across a complete process transcript."""
import json
import re


# Do not flag legitimate dispatcher symbols such as _grid_sampler_2d_cpu_fallback.
_SYMBOL = re.compile(r"\b\w+::\w+(?:\.\w+)?")
_CPU = r"(?<!\w)cpu(?!\w)"
_FALLBACK = r"(?<!\w)fall(?:s|ing)?[\s-]*back(?!\w)"
_GAP = r"[^\n]{0,256}(?:\n[^\n]{0,256})?"
_FALLS_BACK = re.compile(
    rf"{_FALLBACK}{_GAP}{_CPU}|{_CPU}{_GAP}{_FALLBACK}|(?<!\w)(?:cpu[_-]fallback|fallback[_-]cpu)(?!\w)",
    re.I)
_NARROW = re.compile(r"casting\s+input\s+of\s+dtype|\bdtype[_ -]narrowing\b", re.I)
_AUTOGRAD = re.compile(r"an\s+autograd\s+kernel\s+was\s+not\s+registered|missing_autograd_kernel", re.I)


def diagnostic(line):
    """Return warning text or None for protocol data, never scan case identifiers."""
    if line.lstrip().startswith("{"):
        record = json.loads(line)
        if record.get("record") not in ("warning", "diagnostic"):
            return None
        return " ".join(str(record.get(k, "")) for k in ("symbol", "code", "reason_code", "message", "reason"))
    return line.strip()


def warnings(lines):
    """Read text before and after manifests as well as wrapped warning lines.

    Keep a continuation only when a partial warning has not yet been emitted.
    Never associate a new warning with a symbol from an earlier, complete one.
    """
    previous = ""
    for line in lines:
        if not line:
            previous = ""
            continue
        text = previous + "\n" + line if previous else line
        message = _SYMBOL.sub("", text)
        symbols = [s.split(".", 1)[0] for s in _SYMBOL.findall(text)]
        matched = False
        if _FALLS_BACK.search(message):
            yield "CPU fallback", [s for s in symbols if s.startswith("aten::")]
            matched = True
        if _NARROW.search(message):
            yield "backend dtype narrowing", symbols
            matched = True
        if _AUTOGRAD.search(message):
            yield "missing autograd kernel", symbols
            matched = True
        previous = "" if matched else line
