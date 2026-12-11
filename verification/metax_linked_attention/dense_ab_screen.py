"""Run a bounded two-session C500 screen through the frozen model timer."""

import argparse
import fcntl
from hashlib import sha256 as hash_bytes
import json
import math
import os
from pathlib import Path
import runpy
import statistics
import subprocess
import sys
import time
from zipfile import ZipFile

from prefix_service import require, sha256


BASELINE_WHEEL = "c6bff1de7c4bde21c69ecc1ca5fb10de3ebd53f7cc3e5201e808e028d35adcad"
CANDIDATE_WHEEL = "b6b9aff0a4a24cd62d2b1f8ded210e75c18424113cb44e68defb1d8f4dcf0435"
CANDIDATE_OPS = "41d4e712313170ac79350e45c04e432979063c1538725eb88fbfbffa135edc90"
CANDIDATE_LM = "1be924116236c6a8bdd70835116e4f3745c9cd796b8d0e28cd7e0d7da24d0455"
SOURCE_SHA = {
    "controller.py": "70266f7a9ef50a8a8f4c9c3f156c0a39c3c94c47782f7e386b459528a716b29f",
    "plan.json": "0f4b784a3cb78a2a2f35b2d8c63ae87ce33cc59f358df2061631a79547528c0e",
    "performance.py": "8905d1a6907a38f6dceb4c9af269f48fb233c153e3de4906b7faeb33116e824e",
}
WHEEL_NAME = "infinilm-0.1.0-cp310-cp310-linux_x86_64.whl"
SESSIONS = (("aa", "ab", "ab", "aa", "ab"), ("ab", "aa", "ab", "aa", "ab"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, record):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def wheel_libraries(wheel, names):
    with ZipFile(wheel) as archive:
        return {name: hash_bytes(archive.read("infinilm/_lib/" + name)).hexdigest() for name in names}


def freeze(base, out):
    prior = base / "qwen3-state-dense-aa-c5006-long-arm-20261122-r2"
    for name, expected in SOURCE_SHA.items():
        require(sha256(prior / name) == expected, f"frozen timing fixture changed: {name}")
    plan = read(prior / "plan.json")
    require(Path(sys.executable) == Path(plan["python"]), "frozen interpreter changed")
    for name, expected in plan["source_hashes"].items():
        require(sha256(base / name) == expected, f"frozen workload source changed: {name}")
    require(sha256(base / plan["model_lock"]) == plan["model_lock_sha256"], "model lock changed")
    wheel_paths = {
        "old": base / "lm-abi1-old-reference-r3/offline-build/dist" / WHEEL_NAME,
        "candidate": base / "maca-linked-strict-lm.o9ZXAX9Y/lm-clean/offline-build-r2/dist" / WHEEL_NAME,
    }
    wheel_digests = {"old": BASELINE_WHEEL, "candidate": CANDIDATE_WHEEL}
    for role, wheel in wheel_paths.items():
        require(sha256(wheel) == wheel_digests[role], f"{role} wheel hash changed")
    old_libraries = plan["old_libraries"]
    require(wheel_libraries(wheel_paths["old"], old_libraries) == old_libraries, "old wheel library hash changed")
    candidate_libraries = wheel_libraries(wheel_paths["candidate"], old_libraries)
    require(candidate_libraries == {**old_libraries, "libinfiniops.so": CANDIDATE_OPS,
                                    "libinfinilm_runtime.so": CANDIDATE_LM},
            "candidate wheel library identity changed")
    metrics = plan["protocol"]["metrics"]
    plan.update(run=out.name, phase="short descriptive A/A and A/B screen", timed_requests=12,
                sessions=len(SESSIONS), inter_session_seconds=15, pairs_per_session=5,
                fixed_session_order=SESSIONS, candidate_libraries=candidate_libraries,
                wheels={str(wheel): wheel_digests[role] for role, wheel in wheel_paths.items()})
    plan.pop("performance_policy", None)
    plan.pop("sample_size_design", None)
    plan.update(predecessor="The frozen worker and timer are reused. Both wheels were independently screened in this task.",
                screen_interval="Paired log-ratio t intervals, Bonferroni adjusted for the four metrics within each arm family.")
    plan["protocol"] = {"protocol_id": out.name, "baseline_artifact": BASELINE_WHEEL,
                        "candidate_artifact": CANDIDATE_WHEEL, "log_ratio_model": "independent_normal",
                        "family_confidence": 0.95, "metrics": metrics}
    require(Path(f"/sys/bus/pci/devices/{plan['pci_bdf']}/local_cpulist").read_text().strip()
            == plan["device_local_cpus"], "device NUMA topology changed")
    for core, siblings in plan["thread_siblings"].items():
        path = Path(f"/sys/devices/system/cpu/cpu{core}/topology/thread_siblings_list")
        require(path.read_text().strip() == siblings, f"CPU {core} topology changed")
    plan["vendor_library_hashes"] = {
        "/opt/maca/lib/libmcruntime.so": "33d084c513fddf4b4f2a65adbba94c5054e1f71028cca12258734473900e4db2",
        str(base / "wheel-site-3.3.0.2/flash_attn_2_cuda.cpython-310-x86_64-linux-gnu.so"):
            "ebd67eb4797796179e19d459dd571b68939799eee88bb3e1504bad90825bba76",
    }
    check_vendor(plan)
    write(out / "plan.json", plan)
    return prior, plan, wheel_paths


def check_vendor(plan):
    for name, expected in plan["vendor_library_hashes"].items():
        require(sha256(Path(name)) == expected, f"vendor library hash changed: {name}")


def summarize(rows, metrics, t_critical):
    report = {}
    for metric in metrics:
        ratios = [math.log(item["right"][metric] / item["left"][metric]) for item in rows]
        require(all(math.isfinite(value) for value in ratios), f"nonfinite latency ratio for {metric}")
        mean = statistics.mean(ratios)
        sigma = statistics.stdev(ratios)
        width = t_critical(len(ratios) - 1, 0.025 / len(metrics)) * sigma / math.sqrt(len(ratios))
        pct = lambda value: math.expm1(value) * 100
        report[metric] = {
            "independent_pairs": len(ratios),
            "left_median_ns": statistics.median(item["left"][metric] for item in rows),
            "right_median_ns": statistics.median(item["right"][metric] for item in rows),
            "estimate_percent": pct(mean),
            "simultaneous_95pct_interval_percent": [pct(mean - width), pct(mean + width)],
            "paired_log_ratio_stddev_percent": 100 * sigma,
            "observed_pair_range_percent": [pct(min(ratios)), pct(max(ratios))],
        }
    return report


def collect(base, out):
    prior, plan, wheel_paths = freeze(base, out)
    controller = runpy.run_path(str(prior / "controller.py"))
    t_critical = runpy.run_path(str(prior / "performance.py"))["_t_critical"]
    sites = {role: out / f"{role}-site" for role in ("old", "old_control", "candidate")}
    site_hash = {role: plan["old_libraries"] for role in ("old", "old_control")}
    site_hash["candidate"] = plan["candidate_libraries"]
    for role, site in sites.items():
        reference_wheel = "old" if role == "old_control" else role
        with (out / f"{role}-install.log").open("x") as stream:
            subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "--no-index",
                            "--target", str(site), str(wheel_paths[reference_wheel])],
                           stdout=stream, stderr=subprocess.STDOUT, timeout=150, check=True)
    env = os.environ.copy()
    for variable in ("LD_PRELOAD", "CUDA_VISIBLE_DEVICES", "MACA_VISIBLE_DEVICES",
                     "HIP_VISIBLE_DEVICES", "PYTHONHOME"):
        env.pop(variable, None)
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", HF_HUB_OFFLINE="1",
               PYTHONPATH=os.pathsep.join(str(base / name) for name in plan["python_paths"]))
    pairs = {"aa": [], "ab": []}
    reference = None
    node = Path(f"/dev/dri/by-path/pci-{plan['pci_bdf']}-render")
    require(node.is_char_device(), "C500 render node is unavailable")
    with (base / "gemm-health-device-test.lock").open("r") as shared, (
        base / f".c500-{plan['gpu']}-conformance-lock"
    ).open("r") as card:
        for lock in (shared, card):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for session, schedule in enumerate(SESSIONS, start=1):
            if session != 1:
                time.sleep(plan["inter_session_seconds"])
            controller["snapshot"](plan, out, f"session-{session}-start")
            for label, option in (("clock", "--show-clock"), ("power", "--show-power-mode")):
                with (out / f"session-{session}-{label}.log").open("x") as stream:
                    subprocess.run(["mx-smi", "-i", str(plan["gpu"]), option],
                                   stdout=stream, stderr=subprocess.STDOUT, timeout=12, check=True)
            require("Normal" in (out / f"session-{session}-power.log").read_text(),
                    "GPU power mode changed")
            for index, family in enumerate(schedule, start=1):
                roles = ("old", "old_control" if family == "aa" else "candidate")
                order = roles if len(pairs[family]) % 2 == 0 else roles[::-1]
                label = f"s{session:02d}-p{index:02d}-{family}"
                scores = {}
                for role in order:
                    occupied = subprocess.run(["fuser", str(node)], capture_output=True, text=True, timeout=5)
                    require(occupied.returncode == 1 and not occupied.stdout.strip(), "another task holds the render node")
                    site = sites[role]
                    env["LD_LIBRARY_PATH"] = os.pathsep.join(
                        str(name) for name in [site / "infinilm/_lib", *(base / p for p in plan["native_paths"])])
                    scores[role], correctness = controller["arm"](plan, out, f"{label}-{role}", site, env, site_hash[role])
                    if reference is None:
                        require(len(correctness) == 1 and all(s["execution"]["mode"] == "eager"
                                    for s in correctness[0]["steps"]), "reference left eager execution")
                        reference = correctness
                        write(out / "reference.json", reference)
                    require(correctness == reference, "untimed logits, token IDs or execution route changed")
                entry = {"session": session, "pair": label, "order": order, "left": scores[roles[0]],
                         "right": scores[roles[1]]}
                write(out / f"{label}.pair.json", entry)
                pairs[family].append(entry)
                print(f"SCREEN_PAIR_COMPLETE {label}", flush=True)
    check_vendor(plan)
    metrics = tuple(plan["protocol"]["metrics"])
    report = {
        "status": "SCREEN_COMPLETE_NO_FORMAL_VERDICT",
        "scope": "C500 ordinal 6, fixed Qwen3-0.6B BF16 TP1 B1/P17/D16 eager",
        "independent_pairs": {family: len(rows) for family, rows in pairs.items()},
        "requests_per_fresh_worker": plan["timed_requests"],
        "warmups_per_fresh_worker": plan["warmups"],
        "shared_timer_controller_sha256": SOURCE_SHA["controller.py"],
        "plan_sha256": sha256(out / "plan.json"),
        "same_logits_tokens_and_modes_on_all_workers": True,
        "loaded_library_hashes": site_hash,
        "aa_noise": summarize(pairs["aa"], metrics, t_critical),
        "ab_observed_change": summarize(pairs["ab"], metrics, t_critical),
        "formal_performance_qualified": False,
    }
    write(out / "comparison.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    collect(args.base.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
