#!/usr/bin/env python3
"""Compare generated LM overload mappings with the frozen native inventory."""

import argparse
from collections import defaultdict
import json
from pathlib import Path


def audit(catalog, manifest):
    capabilities = {row["operator"]: row for row in manifest["capabilities"]}
    overloads = defaultdict(list)
    seen = set()
    for row in catalog:
        if row["key"] in seen:
            raise ValueError(f"duplicate compatibility overload {row['key']}")
        seen.add(row["key"])
        overloads[row["operator"]].append(row)
    if capabilities.keys() != overloads.keys():
        missing = sorted(capabilities.keys() - overloads.keys())
        extra = sorted(overloads.keys() - capabilities.keys())
        raise ValueError(f"compatibility inventory differs: missing={missing}, extra={extra}")

    operators = []
    for op, rows in sorted(overloads.items()):
        capability = capabilities[op]
        declarations = [row for row in rows if row.get("declaration_only")]
        if declarations and (not capability["public_api_only"] or capability["devices"] or
                any(provider["operator"] == op for provider in manifest["providers"]) or
                any("legacy_unsupported" not in row or row.get("canonical_contract") for row in declarations)):
            raise ValueError(f"declaration-only mapping contradicts frozen implementation inventory: {op}")
        unsupported = {row["key"]: row["legacy_unsupported"] for row in rows
                       if "legacy_unsupported" in row}
        mapped = [row["key"] for row in rows if row.get("canonical_contract")]
        if set(mapped) & unsupported.keys():
            raise ValueError(f"conflicting modern mapping and unsupported overload for {op}")
        accounted = set(mapped) | unsupported.keys()
        unmapped = [row["key"] for row in rows if row["key"] not in accounted]
        operators.append({
            "operator": op,
            "legacy_classes": sorted({row["class_name"] for row in rows}),
            "legacy_overloads": len(rows),
            "mapped_overloads": len(mapped),
            "legacy_unsupported_overloads": unsupported,
            "unmapped_overloads": unmapped,
            "frozen_devices": capability["devices"],
            "frozen_public_api_only": capability["public_api_only"],
        })
    return {
        "scope": "generated mapping inventory; execution and performance require separate evidence",
        "mapping_complete": all(not row["unmapped_overloads"] for row in operators),
        "operator_count": len(operators),
        "overload_count": len(catalog),
        "fully_mapped_operator_count": sum(row["mapped_overloads"] == row["legacy_overloads"] for row in operators),
        "fully_accounted_operator_count": sum(not row["unmapped_overloads"] for row in operators),
        "mapped_overload_count": sum(row["mapped_overloads"] for row in operators),
        "legacy_unsupported_overload_count": sum(len(row["legacy_unsupported_overloads"]) for row in operators),
        "operators": operators,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compat-catalog", required=True, type=Path)
    parser.add_argument("--native-manifest", required=True, type=Path)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    report = audit(json.loads(args.compat_catalog.read_bytes()),
                   json.loads(args.native_manifest.read_bytes()))
    print(json.dumps(report, indent=2))
    return int(args.require_complete and not report["mapping_complete"])


if __name__ == "__main__":
    raise SystemExit(main())
