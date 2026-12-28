"""Synthetic linked identities and complete runner records for offline tests."""
import json


def verified_report(evidence):
    identity = dict(device=evidence["device"], torch=evidence["torch"], runtime="c" * 64,
                    library=evidence["library"], runner="d" * 64, transcript="b" * 64,
                    inputs=dict(providers="e" * 64, options="f" * 64, runtime="c" * 64,
                                packages=[evidence["package"]]))
    return dict(evidence, runs=[identity])


def runner_log(root, library, failures=None):
    from aten_pack.qualify import checksum
    from runner_codegen import canonical_case_hash

    manifest = json.loads((root / "manifest.json").read_text())
    identity = verified_report(dict(device=manifest["device"], torch=manifest["torch"],
                                    package=checksum(root), library=library))["runs"][0]
    identity.pop("transcript")
    required, rows = [], []
    passed = rejected = failed = 0
    for name in manifest["generated"]:
        suite = json.loads((root / f"suites/functional/{name}.json").read_text())
        contract = suite["contract"]
        for case in suite["cases"]:
            key = contract + "/" + case["name"]
            digest = canonical_case_hash(contract, case)
            required.append(dict(case=key, case_hash=digest, public_required=True))
            for entry in ("provider", "functional_default"):
                public = entry == "functional_default"
                row = dict(case=key, case_hash=digest, device=manifest["device"], entry=entry,
                           provider="policy_default" if public else "aten." + contract,
                           build_expected_sdk=dict(sha256=library, runner_sha256=identity["runner"]))
                if public and key in (failures or {}):
                    row.update(provider="", status="fail", phase="invocation", reason=failures[key])
                    failed += 1
                elif case.get("expect_reject"):
                    row["status"] = "expected_rejection"
                    rejected += 1
                else:
                    row["status"] = "pass"
                    row["synchronized_functional_us" if public else "synchronized_call_us"] = [1., 2., 3.]
                    passed += 1
                rows.append(row)
    header = dict(record="run_manifest", explicit_stream=True, required_selected=required,
                  required_selected_cases=len(required), selected_cases=len(required))
    if failed:
        footer = f"FAILED invocations={failed} passed={passed} unsupported=0 unexecuted=0 missing_providers=0"
    else:
        footer = json.dumps(dict(record="run_summary", status="development_pass", selected_cases=len(required),
                                 executed_invocations=passed, expected_rejections=rejected,
                                 public_invocations=len(required), unsupported_cases=0))
    return ["INFINIOPS_VERIFIED " + json.dumps(identity), json.dumps(header), *map(json.dumps, rows), footer]


def runner_report(root, library, failures=None):
    from aten_pack.qualify import evaluate

    manifest = json.loads((root / "manifest.json").read_text())
    return evaluate(root, runner_log(root, library, failures), manifest["device"], library,
                    manifest["torch"], screen=bool(failures))
