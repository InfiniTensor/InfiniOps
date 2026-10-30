"""Evidence inventory of pinned LM sources; lexical evidence is not qualification."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re

from .sources import (
    PROJECTS,
    SourceError,
    check_sources,
    manifest_digest,
    read_lock,
    sha256_file,
    tree_manifest,
)


PROFILE = "scripts/configs/infiniops_ops_nvidia_dense_sampling_torch_free.json"
SOURCE_SUFFIXES = {".h", ".hpp", ".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh"}
TYPE_NAMES = {
    "Config",
    "Handle",
    "Tensor",
    "DataType",
    "Device",
    "Operator",
    "Cloneable",
    "TuningManager",
}
_TOKENS = re.compile(
    r'//[^\n]*|/\*[\s\S]*?\*/|R"(?P<delimiter>[^ ()\\\t\r\n]{0,16})\([\s\S]*?\)(?P=delimiter)"'
    r'|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\''
)
_QUALIFIED = re.compile(
    r"\binfini\s*::\s*ops\s*::\s*([A-Za-z_]\w*)(?:\s*::\s*([A-Za-z_]\w*))?"
)
_CALL = re.compile(
    r"\b([A-Za-z_]\w*(?:::\w+)*)\s*::\s*(Call|Make|CanMake|DefaultConfig|MakeReturnValue|active_implementation_indices)\s*(?:<[^;{}]*?>\s*)?\("
)
_SUBMIT = re.compile(
    r"\b(?:[A-Za-z_]\w*::)*submit(?:_[a-z]+)?\s*(?:<\s*([^;{}]*?)\s*>\s*)?\("
)
_REGISTRATION = re.compile(
    r"\b(INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL)\s*\(\s*(\w+)\s*,"
    r'|\b(register_model_config|register_causal_lm_model)\s*\(\s*"([^"\n]+)"'
)
DEPENDENCIES = {
    "ops": re.compile(r"\binfini\s*::\s*ops\b|\binfiniops\b|infini/ops\.h", re.I),
    "rt": re.compile(r"\binfini\s*::\s*rt\b|\binfinirt\b|infini/rt\.h", re.I),
    "ccl": re.compile(r"\binfiniccl\b|\binfini\s*::\s*ccl\b|infini/ccl\.h", re.I),
    "core": re.compile(r"\binfinicore\b", re.I),
    "torch": re.compile(r"\btorch\b|\blibtorch\w*\b|\bat::", re.I),
    "cuda": re.compile(r"\bCUDA\b|\bcuda[A-Z]\w*|\bcublas\w*|\bCUDAToolkit\b"),
    "nccl": re.compile(r"\bnccl\w*", re.I),
    "sampling": re.compile(r"\bsampling\.so\b|\bflashinfer\w*", re.I),
    "tvm_ffi": re.compile(r"\blibtvm_ffi\b|\btvm_ffi\b", re.I),
    "dsl": re.compile(r"\btriton\b|\bninetoothed\b", re.I),
}


def mask_cpp(text, *, strings=True):
    def replace(match):
        token = match.group()
        if strings or token.startswith(("//", "/*")):
            return "".join("\n" if char == "\n" else " " for char in token)
        return token

    return _TOKENS.sub(replace, text)


def _location(project, path, text, offset):
    line = text.count("\n", 0, offset) + 1
    lines = text.splitlines()
    return {
        "project": project,
        "path": path,
        "line": line,
        "source": lines[line - 1].strip() if line <= len(lines) else "",
    }


def _read(path):
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise SourceError(f"Expected UTF-8 source: {path}") from error


def scan_lm(lm_root, operator_classes):
    """Scan C/C++ runtime sources, keeping configuration types separate from ops."""
    lm_root = Path(lm_root)
    references, calls, includes, registrations, aliases = [], [], [], [], []
    runtime = lm_root / "csrc"
    if not runtime.is_dir():
        raise SourceError(f"Missing LM runtime sources: {runtime}")
    # Path ordering is host-specific (Windows folds case). Serialized evidence
    # uses one case-sensitive POSIX relative-path order on every platform.
    for path in sorted(
        runtime.rglob("*"), key=lambda p: p.relative_to(lm_root).as_posix()
    ):
        if not path.is_file() or path.suffix not in SOURCE_SUFFIXES:
            continue
        relative = path.relative_to(lm_root).as_posix()
        text = _read(path)
        code = mask_cpp(text)
        comments_removed = mask_cpp(text, strings=False)
        for match in _QUALIFIED.finditer(code):
            symbol, member = match.groups()
            if symbol in TYPE_NAMES or symbol.endswith(("Config", "Handle")):
                category = (
                    "configuration_type"
                    if symbol.endswith("Config")
                    else "infrastructure_type"
                )
            elif symbol in operator_classes:
                category = "operator"
            else:
                category = "unresolved_ops_symbol"
            references.append(
                {
                    **_location("InfiniLM", relative, text, match.start()),
                    "symbol": symbol,
                    "member": member,
                    "category": category,
                }
            )
        for match in _CALL.finditer(code):
            calls.append(
                {
                    **_location("InfiniLM", relative, text, match.start()),
                    "form": match.group(2),
                    "target": match.group(1),
                    "resolution": "lexical",
                    "template_argument": None,
                }
            )
        for match in _SUBMIT.finditer(code):
            calls.append(
                {
                    **_location("InfiniLM", relative, text, match.start()),
                    "form": "submit",
                    "target": "submit",
                    "resolution": "lexical",
                    "template_argument": re.sub(r"\s+", " ", match.group(1)).strip()
                    if match.group(1)
                    else None,
                }
            )
        for match in re.finditer(
            r'^[ \t]*#[ \t]*include\s*[<"]([^>"\n]+)[>"]', comments_removed, re.M
        ):
            includes.append(
                {
                    **_location("InfiniLM", relative, text, match.start()),
                    "include": match.group(1),
                }
            )
        for match in _REGISTRATION.finditer(comments_removed):
            prefix = code[code.rfind("\n", 0, match.start()) + 1 : match.start()]
            if (
                re.match(r"\s*#\s*define\b", prefix)
                or not code[match.start() : match.start() + 1].strip()
            ):
                continue
            registrations.append(
                {
                    **_location("InfiniLM", relative, text, match.start()),
                    "registration": match.group(1) or match.group(3),
                    "model_type": match.group(2) or match.group(4),
                }
            )
        for match in re.finditer(
            r"\b(?:namespace\s+\w+\s*=\s*infini::ops|using\s+namespace\s+infini::ops)\s*;",
            code,
        ):
            aliases.append(_location("InfiniLM", relative, text, match.start()))
    models_root = runtime / "models"
    directories = (
        sorted(p.name for p in models_root.iterdir() if p.is_dir())
        if models_root.is_dir()
        else []
    )
    return {
        "references": references,
        "call_forms": calls,
        "includes": includes,
        "models": {"directories": directories, "registrations": registrations},
        "namespace_aliases_requiring_review": aliases,
    }


def public_headers(ops_root):
    ops_root = Path(ops_root)
    paths = set(ops_root.glob("include/**/*.h"))
    paths.update(ops_root.glob("src/base/**/*.h"))
    paths.update(ops_root.glob("src/common/**/*.h"))
    paths.update(ops_root.glob("src/*.h"))
    headers, classes = [], {}
    for path in sorted(paths, key=lambda p: p.relative_to(ops_root).as_posix()):
        text = _read(path)
        code = mask_cpp(text)
        relative = path.relative_to(ops_root).as_posix()
        declared = []
        for match in re.finditer(
            r"\bclass\s+(\w+)\s*:\s*public\s+Operator\s*<\s*\1\s*>", code
        ):
            name = match.group(1)
            classes[name] = {
                "path": relative,
                "line": code.count("\n", 0, match.start()) + 1,
            }
            declared.append(name)
        headers.append(
            {
                "path": relative,
                "sha256": sha256_file(path),
                "operator_classes": declared,
                "scope": "declaration-input-not-automatic-public-API",
            }
        )
    if not headers or not classes:
        raise SourceError("Pinned Ops public declaration inputs are missing")
    return headers, classes


def read_profile(ops_root, profile=PROFILE):
    path = Path(ops_root) / profile
    content = json.loads(_read(path))
    if not isinstance(content, dict) or not content:
        raise SourceError("Empty/invalid Ops profile")
    result = []
    for name, selection in content.items():
        if not isinstance(selection, dict):
            raise SourceError(f"Unsupported selection: {name}")
        api_only = selection.get("public_api_only") is True
        slots = selection.get("implementations", [])
        if api_only:
            if set(selection) != {"public_api_only"}:
                raise SourceError(f"Ambiguous API-only selection: {name}")
        elif (
            set(selection) != {"implementations"}
            or not isinstance(slots, list)
            or not slots
            or any(type(x) is not int or x < 0 for x in slots)
            or len(set(slots)) != len(slots)
        ):
            raise SourceError(f"Invalid implementation selection: {name}")
        result.append(
            {
                "operator": name,
                "class_name": "".join(p.capitalize() for p in name.split("_")),
                "implementation_slots": slots,
                "public_api_only": api_only,
                "runtime_qualified": False,
            }
        )
    return {"path": profile, "sha256": sha256_file(path), "entries": result}


def dependency_references(source_root):
    references = []
    source_root = Path(source_root)
    for project in PROJECTS:
        root = source_root / project
        for path in sorted(
            root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()
        ):
            if not path.is_file():
                continue
            relative = path.relative_to(root).as_posix()
            # Full LM source/build closure, other projects' build/package boundaries.
            is_lm_code = project == "InfiniLM" and path.suffix in SOURCE_SUFFIXES
            is_build = (
                path.name
                in {
                    "CMakeLists.txt",
                    "setup.py",
                    "pyproject.toml",
                    "xmake.lua",
                    ".gitmodules",
                }
                or path.suffix in {".cmake", ".lua", ".sh", ".yml", ".yaml"}
                or path.name.endswith(".cmake.in")
            )
            if not (is_lm_code or is_build):
                continue
            text = _read(path)
            for line_number, line in enumerate(text.splitlines(), 1):
                for category, pattern in DEPENDENCIES.items():
                    if pattern.search(line):
                        references.append(
                            {
                                "project": project,
                                "path": relative,
                                "line": line_number,
                                "category": category,
                                "source": line.strip(),
                                "resolution": "lexical-reference-not-proven-runtime-dependency",
                            }
                        )
    return references


def collect_inventory(source_root, lock_path=None):
    source_root = Path(source_root)
    integrity = None
    if lock_path is not None:
        integrity = check_sources(source_root, lock_path)
        if integrity["status"] != "verified":
            raise SourceError(
                f"Refusing inventory of modified sources: {integrity['changes']}"
            )
        identities = {
            name: {
                k: record[k]
                for k in (
                    "repository",
                    "revision",
                    "archive_sha256",
                    "source_manifest_sha256",
                )
            }
            for name, record in read_lock(lock_path)["projects"].items()
        }
    else:
        identities = {
            name: {
                "source_manifest_sha256": manifest_digest(
                    tree_manifest(source_root / name)
                )
            }
            for name in PROJECTS
        }
    headers, classes = public_headers(source_root / "InfiniOps")
    lm = scan_lm(source_root / "InfiniLM", classes)
    profile = read_profile(source_root / "InfiniOps")
    used_ops = sorted(
        {r["symbol"] for r in lm["references"] if r["category"] == "operator"}
    )
    profile_classes = {row["class_name"] for row in profile["entries"]}
    return {
        "format_version": 1,
        "kind": "infiniops-lm-source-inventory",
        "status": "inventory-only",
        "qualification": "not-run",
        "source_integrity": integrity,
        "source_identities": identities,
        **lm,
        "ops_declaration_inputs": headers,
        "profile": profile,
        "dependency_references": dependency_references(source_root),
        "summary": {
            "lm_operator_classes": used_ops,
            "lm_operator_class_count": len(used_ops),
            "configuration_types": sorted(
                {
                    r["symbol"]
                    for r in lm["references"]
                    if r["category"] == "configuration_type"
                }
            ),
            "unresolved_ops_symbols": sorted(
                {
                    r["symbol"]
                    for r in lm["references"]
                    if r["category"] == "unresolved_ops_symbol"
                }
            ),
            "operators_missing_from_profile": sorted(set(used_ops) - profile_classes),
            "profile_only_classes": sorted(profile_classes - set(used_ops)),
            "profile_count": len(profile["entries"]),
            "model_directory_count": len(lm["models"]["directories"]),
            "model_registration_count": len(lm["models"]["registrations"]),
            "call_form_counts": dict(
                sorted(Counter(r["form"] for r in lm["call_forms"]).items())
            ),
        },
        "limitations": [
            "Lexical scan, not a C++ AST or complete call graph; generic template calls and declarations require review.",
            "Model directories/registrations do not establish model correctness, runnable checkpoints or device coverage.",
            "Profile slots and API-only declarations do not establish executable support or performance.",
            "Unqualified aliases, preprocessor variants, generated code and dynamic loading need build/runtime evidence.",
        ],
    }
