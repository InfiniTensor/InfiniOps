"""Turn direct-call evidence into an SDK-specific list of eligible bindings."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from package_identity import checksum
from runner_codegen import canonical_case_hash


def _digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def require_identity(evidence):
    """Only a complete transcript tied to an actual SDK and client can promote."""
    runs = evidence.get("runs")
    if not runs or not isinstance(runs, list):
        raise ValueError("missing verified runtime identity")
    for run in runs:
        if not isinstance(run, dict) or not isinstance(run.get("inputs"), dict):
            raise ValueError("missing build inputs")
        inputs = run["inputs"]
        if (not _digest(run.get("runner")) or not _digest(run.get("library")) or
                not _digest(run.get("transcript")) or not isinstance(inputs.get("packages"), list) or
                any(run.get(k) != evidence.get(k) for k in ("device", "torch", "library")) or
                not _digest(inputs.get("providers")) or not _digest(inputs.get("options")) or
                not _digest(evidence.get("package")) or
                evidence["package"] not in inputs.get("packages", ())):
            raise ValueError("tested library, runner, SDK or package identity mismatch")


def certify(out, evidence):
    """Promote only the entire, byte-identical candidate executed on this SDK."""
    require_identity(evidence)
    path = out / "manifest.json"
    manifest = json.loads(path.read_text())
    if checksum(out) != evidence.get("package") or any(
            manifest[k] != evidence.get(k) for k in ("torch", "device", "unavailable")):
        raise ValueError("package or SDK differs from the tested candidate")
    if (not manifest.get("trial") or not manifest["generated"] or evidence.get("failed") != {} or
            evidence.get("failed_precision") != {} or
            set(manifest["generated"]) != set(evidence.get("qualified", {})) or
            not re.fullmatch("[0-9a-f]{64}", evidence.get("library", ""))):
        raise ValueError("incomplete qualification")
    for name, observations in evidence["qualified"].items():
        suite = json.loads((out / "suites/functional" / (name + ".json")).read_text())
        expected = {suite["contract"] + "/" + c["name"] for c in suite["cases"] if not c.get("expect_reject")}
        if not expected or expected != set(observations.get("cases", {})):
            raise ValueError(f"missing observations for {name}")
    manifest.update(trial=False, tested_package=evidence["package"], tested_library=evidence["library"],
                    tested_runs=evidence["runs"])
    path.write_text(json.dumps(manifest, allow_nan=False, sort_keys=True) + "\n")


def joint_log(lines, device, library):
    """Validate a complete runner transcript, preserving all rows for downstream checks.

    The launcher must independently verify the loaded SDK. All observations,
    including those for other providers, participate in the run-level checks.
    """
    manifest = summary = None
    required, inputs, observations = {}, {}, set()
    passed = rejected = public = 0
    checked, public_checked = set(), set()
    for line in lines:
        if not line.lstrip().startswith("{"):
            yield line  # Preserve warnings, including nested CPU fallback.
            continue
        row = json.loads(line)
        if row.get("record") == "run_manifest":
            if manifest is not None or not row.get("required_selected"):
                raise ValueError("expected one nonempty joint run")
            manifest = row
            for item in row["required_selected"]:
                required[item["case"]] = item["case_hash"]
            if len(required) != len(row["required_selected"]) or len(required) != row["required_selected_cases"]:
                raise ValueError("ambiguous joint selection")
            yield line
            continue
        if manifest is None or summary is not None:
            raise ValueError("record outside joint run")
        if row.get("record") == "run_summary":
            summary = row
            yield line
            continue
        case, provider = row["case"], row["provider"]
        if (row.get("device") != device or row.get("build_expected_sdk", {}).get("sha256") != library or
                inputs.setdefault(case, row["case_hash"]) != row["case_hash"] or
                required.get(case, row["case_hash"]) != row["case_hash"]):
            raise ValueError("joint observation identity mismatch")
        # Functional validation may reject before any implementation is selected.
        if (not provider and row["status"] in ("expected_rejection", "not_qualified")
                and row.get("entry") == "functional_default"):
            provider = "policy_default"
        if (case, provider) in observations:
            raise ValueError("duplicate joint observation")
        observations.add((case, provider))
        status = row["status"]
        if status in ("pass", "expected_rejection"):
            passed += status == "pass"
            rejected += status == "expected_rejection"
            entry = row["entry"]
            checked.add(case)
            if entry == "functional_default":
                public += 1
                public_checked.add(case)
            if (not provider or entry not in ("functional_default", "provider") or
                    (entry == "functional_default") != (provider == "policy_default")):
                raise ValueError("incorrect joint invocation path")
            if status == "pass":
                data = row.get("synchronized_functional_us" if entry == "functional_default"
                               else "synchronized_call_us", [])
                if len(data) < 3 or not all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in data):
                    raise ValueError("missing joint timing")
        elif status != "not_qualified":
            raise ValueError("failed joint observation")
        yield line
    if (not summary or summary.get("status") not in ("pass", "development_pass") or
            summary.get("unsupported_cases") != 0 or not required.keys() <= checked or
            summary.get("public_invocations", public) != public or
            any(item.get("public_required") and item["case"] not in public_checked
                for item in manifest["required_selected"]) or
            len(inputs) != manifest["selected_cases"] or len(inputs) != summary.get("selected_cases") or
            passed != summary.get("executed_invocations") or rejected != summary.get("expected_rejections")):
        raise ValueError("incomplete joint run")


def evaluate(package, log, device, library, sdk, nested=None, *, additional=()):
    """Verify every full runner transcript before using its ATen observations.

    A suite can be sharded across several runners. Each must load the same SDK,
    attest its own client and pass the complete run-level checks independently.
    """
    runs = []

    def project():
        for lines in (log, *additional):
            identity = None
            started = False
            transcript = hashlib.sha256()
            for line in joint_log(lines, device, library):
                transcript.update(line.rstrip("\r\n").encode() + b"\n")
                if line.startswith("INFINIOPS_VERIFIED "):
                    if identity is not None or started:
                        raise ValueError("ambiguous runtime identity")
                    identity = json.loads(line.split(" ", 1)[1])
                    runs.append(identity)
                    continue
                if not line.lstrip().startswith("{"):
                    yield line
                    continue
                row = json.loads(line)
                if row.get("record") == "run_manifest":
                    if not identity or (device != "cpu" and not row.get("explicit_stream")):
                        raise ValueError("missing runtime verification or explicit stream")
                    if any(type(item.get("public_required")) is not bool for item in row["required_selected"]):
                        raise ValueError("missing public coverage declaration")
                    started = True
                    if len(runs) == 1:
                        yield line
                elif row.get("record") == "run_summary":
                    if "public_invocations" not in row:
                        raise ValueError("missing public coverage summary")
                elif "case" in row:
                    if row["build_expected_sdk"].get("runner_sha256") != identity.get("runner"):
                        raise ValueError("loaded runner differs from linked client")
                    if row["provider"] in ("", "policy_default", "aten." + row["case"].split("/")[0]):
                        yield line
            identity["transcript"] = transcript.hexdigest()

    report = _observations(package, project(), device, library, sdk, nested)
    report["runs"] = runs
    require_identity(report)
    return report


def _observations(package, log, device, library, sdk, nested=None):
    """Project individual observations. Not admissible as release evidence alone."""
    manifest = json.loads((package / "manifest.json").read_text())
    if manifest.get("device") != device or manifest.get("torch") != sdk:
        raise ValueError("candidate target or Torch version mismatch")
    expected = {}
    required = {}
    optional = {}
    missing_precision = {}
    seen = set()
    evidence = {}
    errors = {}
    for name in manifest["generated"]:
        suite = json.loads((package / "suites" / "functional" / (name + ".json")).read_text())
        key = suite["contract"]
        required[name], optional[name] = {}, {}
        for case in suite["cases"]:
            state = "expected_rejection" if case.get("expect_reject") else "pass"
            case_id = key + "/" + case["name"]
            if case_id in expected:
                raise ValueError(f"duplicate case in candidate: {case_id}")
            dtype = case["name"].removeprefix("dense_")
            probes = manifest.get("precision", {}).get(name, {})
            if case["name"] == "dense_" + dtype and probes.get(dtype) == "added":
                optional[name][case_id] = dtype
            else:
                required[name][case_id] = state
            expected[case_id] = (name, canonical_case_hash(key, case), state)
        if set(required[name].values()) != {"pass", "expected_rejection"}:
            raise ValueError(f"missing positive or negative fixture: {name}")
        evidence[name] = {}

    def reject(name, case, reason):
        if case in optional[name]:
            missing_precision.setdefault(name, {})[optional[name][case]] = reason
        else:
            errors[name] = reason

    run = False
    fallback = set()
    for line in log:
        if run and not line.startswith("{") and "an autograd kernel was not registered" in line:
            match = re.search(r"(\w+::\w+): an autograd kernel was not registered", line)
            names = (nested or {}).get(match[1], []) if match else []
            if not names or set(names) - set(manifest.get("vjp", [])):
                raise ValueError("unattributed missing autograd kernel requires review")
            for name in names:
                errors[name] = f"missing autograd kernel for {match[1]}"
        if run and not line.startswith("{") and "Casting input of dtype" in line:
            names = (nested or {}).get("narrowing", [])
            if not names or set(names) - set(evidence):
                raise ValueError("unattributed backend dtype narrowing requires review")
            for name in names:
                errors[name] = "backend reported dtype narrowing"
        if run and not line.startswith("{") and re.search(
                r"fall(?:s|ing)?[ -]?back.*?\bCPU\b|\bCPU\b.*?fallback", line, re.I):
            symbols = re.findall(r"aten::[A-Za-z_0-9]+", line)
            if not symbols:
                raise ValueError("unattributed CPU fallback requires review")
            fallback.update(symbols)
        if not line.lstrip().startswith("{") or not ('"record"' in line or '"status"' in line):
            continue
        row = json.loads(line)
        if row.get("record") == "run_manifest":
            if run or (device != "cpu" and not row.get("explicit_stream")):
                raise ValueError("expected one run and an explicit device stream")
            run = True
            continue
        case = row.get("case")
        if case not in expected:
            continue
        name, fingerprint, state = expected[case]
        if not run or row.get("device") != device or row.get("case_hash") != fingerprint:
            raise ValueError(f"inconsistent case identity for {name}")
        if row.get("build_expected_sdk", {}).get("sha256") != library:
            raise ValueError(f"inconsistent library identity for {name}")
        entry = row.get("entry")
        if not entry and row.get("status") == "not_qualified":
            entry = "provider" if row.get("provider") else "functional_default"
        if entry not in ("provider", "functional_default"):
            raise ValueError(f"unexpected entry for {name}")
        key = (case, entry)
        if key in seen:
            raise ValueError(f"duplicate observation for {name}")
        seen.add(key)
        if row.get("status") != state:
            reason = row.get("reason") or row.get("status") or "missing status"
            reject(name, case, reason.splitlines()[0][:280])
            continue
        if entry == "provider" and row["provider"] != "aten." + case.split("/")[0]:
            raise ValueError("substituted provider")
        timing = row.get("synchronized_call_us", [])
        if state == "pass" and entry == "provider" and (len(timing) < 3 or not all(
                type(v) in (float, int) and math.isfinite(v) and v > 0 for v in timing)):
            reject(name, case, "missing valid direct-call timings")
            continue
        evidence[name][key] = timing
    if not run:
        raise ValueError("missing runner manifest")
    for symbol in fallback:
        affected = [k for k, schema in manifest["generated"].items()
                    if schema.split("(")[0].split(".")[0] == symbol]
        affected.extend((nested or {}).get(symbol, []))
        if not affected or set(affected) - set(evidence):
            raise ValueError(f"nested CPU fallback requires review: {symbol}")
        for name in affected:
            errors[name] = f"backend reported CPU fallback in {symbol}"
    qualified = {}
    for name, observations in evidence.items():
        if name in errors:
            continue
        timings = {}
        for case in [*required[name], *optional[name]]:
            if any((case, key) not in observations for key in ("provider", "functional_default")):
                dtype = optional[name].get(case)
                if not dtype or dtype not in missing_precision.get(name, {}):
                    reject(name, case, "incomplete positive or rejection coverage")
            elif required[name].get(case, "pass") == "pass":
                timings[case] = observations[case, "provider"]
        if name not in errors:
            timing = next(iter(timings.values()))
            qualified[name] = dict(median_us=median(timing), samples_us=timing,
                                   cases=timings)
    return dict(device=device, torch=sdk, library=library, package=checksum(package),
                failed_precision=missing_precision,
                qualified=qualified, failed=errors, unavailable=manifest["unavailable"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--torch", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--joint", action="store_true", help="complete joint validation is always enabled")
    parser.add_argument("--additional-log", type=Path, action="append", default=[],
                        help="additional complete client transcript for a split suite")
    parser.add_argument("--nested", type=Path, help="reviewed dispatcher symbol to affected contracts JSON")
    args = parser.parse_args()
    with ExitStack() as files:
        logs = [files.enter_context(path.open()) for path in (args.log, *args.additional_log)]
        result = evaluate(args.package, logs[0], args.device, args.sha256, args.torch,
                          json.loads(args.nested.read_text()) if args.nested else None,
                          additional=logs[1:])
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True))
    failures = sum(map(len, result["failed_precision"].values()))
    print(len(result["qualified"]), "base contracts passed,", len(result["failed"]),
          "failed or missing,", failures, "additional precision cases failed or missing")
    return int(bool(result["failed"] or failures))


if __name__ == "__main__":
    raise SystemExit(main())
