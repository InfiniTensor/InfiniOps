"""Build a separate, SDK-locked package of reviewed supplementary ATen calls."""
import argparse
from pathlib import Path
import json
import re
import shutil
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from aten_pack import positive
from aten_pack.generate import read_contract, write_json
from aten_pack.qualify import certify
from aten_additional import composition, fixtures, mutation, pairs, remaining


def augment(name, row, spec, suite):
    def replay(key, op, sample):
        reference = pairs if "reads" in row else remaining if "oracle" in row else fixtures
        return reference.lower(key, dict(row, sample=sample))

    def mutate(op, dtype):
        if mutation.catalogue().get(name, {}).get("schema") != str(op):
            raise ValueError(f"{name}: unreviewed mutation schema")
        return mutation.fixture(op, getattr(torch, dtype), False, alternate=True)

    return positive.augment(name, torch._C.parse_schema(row["schema"]), spec, suite, replay, mutation=mutate)


def emit(out, entries, *, index_guards=False, decompositions=()):
    for i in range(0, len(entries), 12):
        shard = entries[i:i+12]
        cls = f"AtenAdditional{i}"
        lines = ['#include "boxed.h"']
        if any(n in decompositions and n.startswith("histogram") for n, _, _ in shard):
            lines.append('#include <mutation/histogram_composition.h>')
        if index_guards:
            lines.append('#include <mutation/indices.h>')
        lines.extend(f"#include <infini/ops/contracts/{name}.h>" for name, _, _ in shard)
        lines.extend(["namespace {", "using namespace infini::ops;",
                      "using namespace infini::ops::aten_ops;"])
        lines.extend(body for _, body, _ in shard)
        lines.extend(["}", f"struct {cls} {{", "  static void publish(infini::ops::sdk::Registry &registry) {",
                      "    using namespace infini::ops::aten_ops;"])
        lines.extend(f"    bind<Impl{cpp}, true>(registry);" for _, _, cpp in shard)
        lines.extend(["  }", "};", f"INFINIOPS_IMPLEMENTATION(GROUP, {cls})", ""])
        (out / f"providers/shard{i}.cc").write_text("\n".join(lines))


def generate(out, dispatch, *, section="standard", empty_outputs=(), profile=None, existing=None):
    version, device = dispatch["torch"], dispatch["device"]
    if device not in {"cpu", "nvidia", "metax", "hygon", "cambricon", "ascend"} or not re.fullmatch(
            r"[A-Za-z0-9_.+-]+", version):
        raise ValueError("invalid target SDK or device")
    for sub in ["contracts/functional", "suites/functional", "include/mutation", "providers"]:
        (out / sub).mkdir(parents=True, exist_ok=False)
    shutil.copy(HERE / "validation.h", out / "include/mutation")
    shutil.copy(HERE.parent / "aten_pack/dense.h", out / "include/mutation")
    shutil.copy(HERE.parent / "aten_pack/boxed.h", out)
    shutil.copy(HERE / "provider-package.cmake", out)
    with (out / "provider-package.cmake").open("a") as config:
        config.write(f"""
file(STRINGS "${{INFINIOPS_ATEN_TORCH}}/version.py" _release REGEX "^__version__")
string(REGEX REPLACE "^[^=]*= *['\\\"]([^'\\\"]+)['\\\"].*$" "\\\\1" _version "${{_release}}")
if(NOT INFINIOPS_ATEN_DEVICE STREQUAL "{device}" OR NOT _version STREQUAL "{version}")
  message(FATAL_ERROR "ATen package requires {device} and Torch {version}")
endif()
""")
    active, gaps, aliases, entries = {}, {}, {}, []
    reviewed = mutation.catalogue() if section in ("all", "standard", "complete", "combined") else {}
    blocked = {}
    if profile is not None:
        if (profile.get("device") != device or profile.get("torch") != version
                or not re.fullmatch("[0-9a-f]{64}", profile.get("probe_library", ""))
                or not set(profile["blocked"]).issubset(r["schema"] for r in reviewed.values())):
            raise ValueError("inconsistent mutation target profile")
        blocked = profile["blocked"]
    additional = fixtures.catalogue() if section in ("all", "standard", "complete", "combined") else {}
    paired = pairs.catalogue() if section in ("all", "pairs", "complete", "combined") else {}
    if paired.keys() & (reviewed.keys() | additional.keys()):
        raise ValueError("duplicate complex entry")
    additional.update(paired)
    extra = {}
    if section in ("remaining", "complete", "recipes", "combined"):
        shutil.copy(HERE / "indices.h", out / "include/mutation")
        extra = remaining.catalogue(empty_outputs=empty_outputs)
        if section in ("recipes", "combined"):
            selected = set(composition.RECIPES)
            if section == "combined":
                selected.update(remaining.INDEX_RECIPES)
            extra = {name: row for name, row in extra.items() if name in selected}
        if extra.keys() & additional.keys():
            raise ValueError("duplicate supplemental variant")
        additional.update(extra)
    elif empty_outputs:
        raise ValueError("empty cache probe applies to the remaining variants only")
    if set(reviewed) & set(additional):
        raise ValueError("duplicate supplemental entry")
    quarantine = (profile or {}).get("quarantine", {})
    known = {row["schema"] for row in (*reviewed.values(), *additional.values())}
    if (not isinstance(quarantine, dict) or not set(quarantine).issubset(known)
            or any(not isinstance(reason, str) or not reason.strip() for reason in quarantine.values())):
        raise ValueError("invalid trial quarantine")

    def admitted(schema):
        keys = dispatch["registrations"].get(schema, [])
        return bool(keys) and (device not in ("ascend", "cambricon") or "PrivateUse1" in keys)

    existing = existing or {}
    owners = {schema: name for name, schema in existing.items() if schema}
    decompositions = {}
    for name, row in [*sorted(reviewed.items()), *sorted(additional.items())]:
        schema = row["schema"]
        if name in existing:
            if existing[name] != schema:
                raise ValueError(f"conflicting contract for {name}: {existing[name]} versus {schema}")
            gaps[name] = "already supplied by the primary package"
            continue
        if schema in owners:
            raise ValueError(f"{name} duplicates primary schema owned by {owners[schema]}")
        if schema in quarantine:
            gaps[name] = "quarantined: " + quarantine[schema]
            continue
        recipe = ()
        if name in extra and not admitted(schema):
            recipe = composition.resolve(name, schema, admitted)
        if not admitted(schema) and not recipe:
            gaps[name] = "target schema or device registration absent"
            continue
        try:
            if name in reviewed:
                spec, suite, header, body, cpp = mutation.lower(name, schema, blocked=blocked.get(schema, ()))
            elif name in extra:
                spec, suite, header, body, cpp = remaining.lower(name, row)
                if name in composition.RECIPES:
                    suite["cases"].extend(composition.examples(name, schema))
                if recipe:
                    body = composition.provider(name, cpp)
                    decompositions[name] = recipe
            elif name in paired:
                spec, suite, header, body, cpp = pairs.lower(name, row)
            else:
                spec, suite, header, body, cpp = fixtures.lower(name, row)
            augment(name, row, spec, suite)
        except (ValueError, RuntimeError, NotImplementedError) as exc:
            gaps[name] = str(exc).splitlines()[0]
            continue
        path = out / f"contracts/functional/{name}.json"
        write_json(path, spec)
        read_contract(path)
        write_json(out / f"suites/functional/{name}.json", suite)
        (out / f"include/mutation/{name}.h").write_text(header)
        entries.append((name, body, cpp))
        active[name] = schema
        for alias in row.get("aliases", []):
            if alias in aliases:
                raise ValueError("duplicate alias " + alias)
            aliases[alias] = name
    if any(name.startswith("histogram") for name in decompositions):
        shutil.copy(HERE / "histogram.h", out / "include/mutation/histogram_composition.h")
    emit(out, entries, index_guards=bool(extra), decompositions=decompositions)
    write_json(out / "manifest.json", dict(generated=active, unavailable=gaps, aliases=aliases,
                                           device=device, torch=version, trial=True,
                                           **({"decompositions": decompositions} if decompositions else {})))
    print(f"{len(active)} candidates, {len(aliases)} aliases, {len(gaps)} unavailable")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dispatch", type=Path, required=True)
    parser.add_argument("--section", choices=("standard", "pairs", "all", "remaining", "complete", "recipes", "combined"),
                        default="standard")
    parser.add_argument("--empty-output", action="append", default=[], choices=sorted(remaining.EMPTY_RESULT_REFERENCES),
                        help="target probe observed an empty auxiliary result")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--trial", action="store_true")
    group.add_argument("--evidence", type=Path)
    parser.add_argument("--profile", type=Path, help="paired mutation capability probe for this target")
    parser.add_argument("--primary", type=Path, help="target primary manifest for exact schema deduplication")
    args = parser.parse_args()
    primary = json.loads(args.primary.read_text()) if args.primary else {}
    dispatch = json.loads(args.dispatch.read_text())
    if args.primary and (any(primary.get(k) != dispatch[k] for k in ("device", "torch"))
                         or not isinstance(primary.get("generated"), dict)):
        parser.error("primary package must match the target")
    generate(args.out, dispatch, existing=primary.get("generated"), section=args.section, empty_outputs=args.empty_output,
             profile=json.loads(args.profile.read_text()) if args.profile else None)
    if args.evidence:
        certify(args.out, json.loads(args.evidence.read_text()))
