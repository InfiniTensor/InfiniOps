"""Expand recipe-required suites into explicit device/case selections for CTest."""
import json
from pathlib import Path
import re
import sys


def selections(generated, assignments):
    declarations = json.loads((generated / "contract-index.json").read_text(encoding="utf-8"))
    by_path = {entry["path"]: entry for entry in declarations["contracts"]}
    requested = {}
    for selection in assignments:
        device, _, path = selection.partition("=")
        if not re.fullmatch(r"[a-z][a-z0-9_]*", device) or path not in by_path:
            raise ValueError(f"invalid required device=contract_path: {selection}")
        requested.setdefault(path, set()).add(device)
    for path, entry in by_path.items():
        name = Path(entry["header"]).stem
        suite = json.loads((generated / "suites" / (name + ".json")).read_text(encoding="utf-8"))
        if not suite["cases"] or suite["contract"] != entry["key"]:
            raise ValueError(f"missing or mismatched installed cases: {path}")
        # Legacy source groups remain intact for all unassigned contracts.
        devices = requested.get(path)
        if devices is None:
            if "external_driver" in suite:
                continue
            if suite.get("component") == {"format": "tensor_cases"}:
                raise ValueError(f"portable suite requires a device assignment: {path}")
            devices = {suite.get("component", {}).get("device", "cpu")}
        for device in sorted(devices):
            for case in suite["cases"]:
                case_id = entry["key"] + "/" + case["name"]
                if any(c in case_id for c in ";\n\r"):
                    raise ValueError(f"invalid CTest selection: {case_id!r}")
                yield device + "=" + case_id


if __name__ == "__main__":
    print(";".join(selections(Path(sys.argv[1]), sys.argv[2:])), end="")
