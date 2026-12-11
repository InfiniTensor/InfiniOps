"""Recompute sampled memory from bound old and new long-run receipts."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


tool = Path(__file__).resolve().parents[1] / "tools" / "review_lm_soak.py"
spec = importlib.util.spec_from_file_location("soak_review_subject", tool)
soak = importlib.util.module_from_spec(spec)
spec.loader.exec_module(soak)


def profile(name, ranks):
    return {"id": name, "options": {"tensor_parallel_size": ranks}, "waves": [[[17, 2], [3, 1]]]}


def campaign(root):
    plan = {"groups": {"continuous_tp2": [profile("dense", 2)], "single_card_rotation": [
        profile(name, 1) for name in ("dense-tp1", "i8", "awq", "gptq")]},
        "workload": {"baseline": {"dense_tp2_seconds": 43200, "single_card_rotations": 6},
                     "candidate": {"dense_tp2_seconds": 129600, "single_card_rotations": 18},
                     "single_card_session_seconds": 1800},
        "ops_sha256": {"baseline": "a" * 64, "candidate": "b" * 64}}
    plan_file = root / "frozen-plan.json"
    soak.write(plan_file, plan)
    plan_hash = soak.sha256(plan_file)
    versions = {}
    status = {"status": soak.TERMINAL_STATUS, "plan_sha256": plan_hash, "versions": versions,
              "planned_active_hours": soak.HOURS, "candidate_ops_sha256": "b" * 64}
    known_oracles = set()
    for role, sessions in soak.schedule(plan).items():
        version = {"active_s": 0, "sessions": []}
        versions[role] = version
        for ordinal, (model, duration) in enumerate(sessions):
            rid = model["id"]
            root_dir = root / role / f"{ordinal:03d}-{rid}"
            root_dir.mkdir(parents=True)
            uuids = ("GPU-1", "GPU-3")[:model["options"]["tensor_parallel_size"]]
            oracle = [[[11, 12], [12]]]
            job = {"profile": model, "seconds": duration,
                   "manifest": {"native_files": {soak.OPS_LIBRARY: plan["ops_sha256"][role]}},
                   "baseline_oracle": oracle if rid in known_oracles else None,
                   "gpu_identity": {str(n): {"uuid": uuid} for n, uuid in enumerate(uuids)}}
            known_oracles.add(rid)
            job_file, samples, report = (root_dir / name for name in
                                         ("worker.json", "samples.jsonl", "report.json"))
            soak.write(job_file, job)
            tail = 70 if role == "candidate" and rid == "dense" else 0
            samples.write_text("".join(json.dumps({"phase": phase, "active_s": at,
                "requests": 2 * cycles, "tokens": 3 * cycles, "rss_kib": 1500 + mem,
                "gpu_mib": dict.fromkeys(uuids, mem)}) + "\n"
                for phase, at, cycles, mem in (("loaded", 0, 0, 5), ("warm", 0, 0, 15),
                                              ("running", 60, 1, 16), ("complete", duration, 2, 17 + tail))),
                encoding="utf-8")
            soak.write(report, {"status": "SOAK_WORKER_COMPLETED", "profile": rid, "elapsed_s": duration,
                                "cycles": 2, "requests": 4, "output_tokens": 6, "oracle": oracle,
                                "input_sha256": soak.sha256(job_file), "samples_sha256": soak.sha256(samples),
                                "library_identity": {"project": {
                                    soak.OPS_LIBRARY: {"sha256": plan["ops_sha256"][role]}}}})
            version["active_s"] += duration
            version["sessions"].append({"profile": rid, "active_s": duration, "requests": 4,
                                        "output_tokens": 6, "report_sha256": soak.sha256(report),
                                        "samples_sha256": soak.sha256(samples)})
    soak.write(root / "status.json", status)
    return plan_hash


class SoakMemoryReviewTests(unittest.TestCase):
    def test_matched_windows_exclude_tail_but_report_long_run_full_peaks(self):
        with tempfile.TemporaryDirectory() as output:
            root = Path(output)
            result = soak.review(root, campaign(root))
        self.assertFalse(result["sdk_qualified"])
        self.assertEqual(len(result["matched_windows"]), 25)
        self.assertEqual(result["per_version"]["candidate"]["active_s"], 72 * 3600)
        self.assertEqual(result["per_version"]["candidate"]["sessions"][0]["gpu_peak_mib"]["GPU-1"], 87)
        matched = result["matched_windows"][0]
        self.assertEqual(matched["horizon_s"], 43200)
        self.assertEqual(matched["candidate"]["gpu_peak_mib"]["GPU-1"], 16)
        self.assertEqual(matched["candidate"]["last_active_s"], 60)

    def test_changed_samples_or_missing_final_receipt_cannot_pass(self):
        with tempfile.TemporaryDirectory() as output:
            root = Path(output)
            plan_hash = campaign(root)
            samples = root / "baseline" / "000-dense" / "samples.jsonl"
            samples.write_text(samples.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "Session receipt differs"):
                soak.review(root, plan_hash)
            status_file = root / "status.json"
            status = soak.read(status_file)
            status["status"] = "RUNNING_SOAK_SESSION"
            soak.write(status_file, status)
            with self.assertRaisesRegex(RuntimeError, "No completed 24 h/72 h soak"):
                soak.review(root, plan_hash)

    def test_inconsistent_cycle_counts_fail_with_intact_receipt(self):
        with tempfile.TemporaryDirectory() as output:
            root = Path(output)
            campaign(root)
            folder = root / "baseline" / "000-dense"
            samples = folder / "samples.jsonl"
            rows = [json.loads(line) for line in samples.read_text(encoding="utf-8").splitlines()]
            rows[2]["tokens"] += 1
            samples.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            report = soak.read(folder / "report.json")
            with self.assertRaisesRegex(RuntimeError, "do not match the frozen workload"):
                soak.audit_samples(samples, report, profile("dense", 2)["waves"], {"GPU-1", "GPU-3"})
