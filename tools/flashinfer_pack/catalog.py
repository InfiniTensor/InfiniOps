"""Discover public FlashInfer Python entry points without importing a CUDA SDK.

Top-level exports, subpackage re-exports, explicit __all__, decorated APIs
and public methods of exported wrappers are candidates, never evidence of
a successful device call. Run against an installed package or an unpacked
wheel. C++ header providers have an independent manifest.
"""
import argparse
import ast
from functools import lru_cache
import hashlib
import json
from pathlib import Path


def _decorated(node):
    for decorator in node.decorator_list:
        if isinstance(decorator, ast.Call):
            decorator = decorator.func
        if getattr(decorator, "id", getattr(decorator, "attr", None)) == "flashinfer_api":
            return True
    return False


def _exports(tree):
    """Read only module-level export statements, not local imports."""
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
            for alias in node.names:
                name = alias.asname or alias.name
                if name.isidentifier() and not name.startswith("_"):
                    yield name, node.module, alias.name
        elif isinstance(node, (ast.If, ast.Try, ast.With)):
            yield from _exports(node)
            for branch in (getattr(node, "orelse", []), getattr(node, "finalbody", [])):
                yield from _exports(ast.Module(body=branch, type_ignores=[]))
            for branch in getattr(node, "handlers", []):
                yield from _exports(branch)
        elif isinstance(node, ast.Assign):
            # FlashInfer exposes the optional prims_ts backend via __getattr__.
            if (any(getattr(t, "id", None) == "_PRIMS_TS_LAZY_EXPORTS" for t in node.targets)
                    and isinstance(node.value, ast.Call) and node.value.args):
                for name in sorted(ast.literal_eval(node.value.args[0])):
                    yield name, "fused_moe", name


def _declared(tree):
    """Collect literal __all__ assignments, including optional extensions."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            if not any(getattr(t, "id", None) == "__all__" for t in node.targets):
                continue
            value = node.value
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            if getattr(node.target, "id", None) != "__all__":
                continue
            value = node.value
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and getattr(node.func.value, "id", None) == "__all__"
              and node.func.attr in ("extend", "append") and node.args):
            value = node.args[0]
        else:
            continue
        elements = getattr(value, "elts", [value])
        for item in elements:
            if isinstance(item, ast.Constant) and isinstance(item.value, str):
                if item.value.isidentifier() and not item.value.startswith("_"):
                    yield item.value


def _paths(root):
    for path in sorted(root.iterdir()):
        if path.name in {"data", "testing", "jit", "trace", "trace_apply", "profiler"}:
            continue
        if path.is_dir() and not path.name.startswith("_"):
            yield from sorted(path.rglob("*.py"))
        elif path.suffix == ".py" and not path.name.startswith("_"):
            yield path


def discover(root):
    root = Path(root)
    init = root / "__init__.py"
    if not init.is_file():
        raise ValueError("expected a flashinfer package directory")
    candidates, failures, public_names = {}, {}, {}

    @lru_cache(128)
    def module(name):
        path = root.joinpath(*name.split("."))
        path = path / "__init__.py" if path.is_dir() else path.with_suffix(".py")
        if not path.is_file():
            return {}
        data = path.read_bytes()
        if "." in name and b"flashinfer_api" not in data:
            return {}
        try:
            tree = ast.parse(data)
        except SyntaxError as exc:
            failures[str(path.relative_to(root))] = str(exc)
            return {}
        # Include all public subpackages, not their implementation trees
        # (some SDKs vendor entire kernel toolchains and benchmarks).
        explicit = set()
        if "." not in name and not name.endswith(("_backend", "_kernels")):
            explicit.update(_declared(tree))
            if path.name == "__init__.py":
                explicit.update(k for k, _, _ in _exports(tree))
        public_names[name] = explicit
        # Discard large kernel bodies as soon as a module has been scanned.
        result = {}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                node.body = []
            elif isinstance(node, ast.ClassDef):
                node.body = [m for m in node.body if isinstance(m, ast.FunctionDef)]
                for method in node.body:
                    method.body = []
            else:
                continue
            result[node.name] = node
        return result

    def add(name, mod, symbol, scope, node):
        if isinstance(node, ast.ClassDef):
            kind = "class"
        elif isinstance(node, ast.FunctionDef):
            kind = "method" if scope == "method" else "function"
        else:
            kind = "unresolved"
        info = dict(module=mod, symbol=symbol, kind=kind, scope=scope)
        if isinstance(node, ast.FunctionDef):
            info["schema"] = ast.unparse(node.args)
        candidates[name] = info

    exports = list(_exports(ast.parse(init.read_bytes())))
    aliases = {}
    for name, mod, symbol in exports:
        aliases.setdefault((mod, symbol), name)
        add(name, mod, symbol, "export", module(mod).get(symbol))
    # Restrict submodule discovery to SDK-marked APIs. An arbitrary
    # module-level helper can download artifacts or run a test harness.
    for path in _paths(root):
        parts = path.relative_to(root).parts
        mod = ".".join(parts[:-1] if path.stem == "__init__" else (*parts[:-1], path.stem))
        if any(p.startswith("_") for p in mod.split(".")):
            continue
        definitions = module(mod)
        declared = public_names.get(mod, set())
        for symbol in sorted(declared):
            public = f"{mod}.{symbol}"
            add(public, mod, symbol, "submodule", definitions.get(symbol))
            if (mod, symbol) in aliases:
                candidates[public]["alias_of"] = aliases[mod, symbol]
        for symbol, node in definitions.items():
            if symbol.startswith("_"):
                continue
            alias = aliases.get((mod, symbol))
            public = alias or f"{mod}.{symbol}"
            if isinstance(node, ast.FunctionDef):
                if symbol not in declared and _decorated(node):
                    dotted = f"{mod}.{symbol}"
                    add(dotted, mod, symbol, "decorated", node)
                    if alias:
                        candidates[dotted]["alias_of"] = alias
            else:
                methods = [f for f in node.body if isinstance(f, ast.FunctionDef)
                           and not f.name.startswith("_") and (alias or symbol in declared or _decorated(f))]
                if methods and not alias and symbol not in declared:
                    add(public, mod, symbol, "owner", node)
                for method in methods:
                    add(f"{public}.{method.name}", mod, f"{symbol}.{method.name}", "method", method)
    version = None
    meta = root / "_build_meta.py"
    if meta.is_file():
        for n in ast.parse(meta.read_bytes()).body:
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "__version__":
                version = ast.literal_eval(n.value)
    return dict(version=version, init_sha256=hashlib.sha256(init.read_bytes()).hexdigest(),
                candidates=dict(sorted(candidates.items())), parse_failures=failures)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("package", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    result = discover(args.package)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if result["parse_failures"]:
        cli.error("incomplete catalog, inspect parse_failures or use a newer Python")
