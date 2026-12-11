"""Verify archived-wheel service results before starting the soak campaign."""

from hashlib import sha256
import json
from pathlib import PurePosixPath


OPS_LIBRARY = "infinilm/_lib/libinfiniops.so"


def verify_handoff(report_paths, *, archive_sha256, wheel_hashes, ops_hashes):
    if set(report_paths) != {"prefix-off", "warm-prefix"}:
        raise ValueError("Both prefix settings are required")
    phases = (("baseline", "baseline", 0), ("candidate", "candidate", 0),
              ("interrupted", "candidate", 86), ("restored", "baseline", 0))
    receipts = {}
    for mode, path in report_paths.items():
        raw = path.read_bytes()
        report = json.loads(raw)
        if (report.get("status") != "ASYNC_SERVICE_AND_ARCHIVED_ROLLBACK_AGREE_AFTER_PROCESS_EXIT"
                or report.get("recovery", {}).get("report_sha256") != archive_sha256
                or len(report.get("phases", ())) != len(phases)):
            raise ValueError(f"{mode} archived recovery is incomplete or used a different archive")
        for row, (phase, role, exit_code) in zip(report["phases"], phases, strict=True):
            if (row.get("phase"), row.get("exit_code"), row.get("wheel_sha256"),
                    row.get("ops_sha256")) != (phase, exit_code, wheel_hashes[role], ops_hashes[role]):
                raise ValueError(f"{mode} {phase} used a different wheel, Ops library or exit status")
            worker_path = path.parent / phase / "service-report.json"
            worker_raw = worker_path.read_bytes()
            if sha256(worker_raw).hexdigest() != row.get("service_report_sha256"):
                raise ValueError(f"{mode} {phase} worker receipt differs")
            worker = json.loads(worker_raw)
            if phase != "interrupted" and ("warm_before_cancel" in worker) != (mode == "warm-prefix"):
                raise ValueError(f"{mode} {phase} worker ran the wrong prefix scenario")
            worker_status = "INTERRUPTED_AFTER_FIRST_TOKEN" if phase == "interrupted" else "ASYNC_SERVICE_DRAINED"
            site = PurePosixPath(row.get("site") or "")
            loaded_path = str(site / OPS_LIBRARY)
            try:
                loaded = worker["runtime"]["project"][OPS_LIBRARY]
                mappings = {path: digest for path, digest in worker["runtime"]["mapped_elf_files"].items()
                            if PurePosixPath(path).name == "libinfiniops.so"}
            except (AttributeError, KeyError, TypeError) as error:
                raise ValueError(f"{mode} {phase} is missing the worker Ops mapping") from error
            expected_hash = ops_hashes[role]
            if (worker.get("status") != worker_status or not site.is_absolute()
                    or loaded != {"path": loaded_path, "sha256": expected_hash}
                    or mappings != {loaded_path: expected_hash}):
                raise ValueError(f"{mode} {phase} worker status or loaded Ops differs")
        receipts[mode] = sha256(raw).hexdigest()
    return receipts
