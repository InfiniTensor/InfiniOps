import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from tools import verify_hygon_mixed_graph_pair as pair


class HygonMixedGraphPairTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.stack = {name: self.library("dtk", name) for name in (
            "libcudart.so.12", "libcublas.so.12", "libinfinirt.so", "libinfiniccl.so",
        )}
        (self.root / "hygon-stack.lock.json").write_text(
            json.dumps({name: pair.sha256_file(path) for name, path in self.stack.items()})
        )
        self.old_sdk = self.library("old-sdk", "libinfiniops.so")
        self.new_sdk = self.library("new-sdk", "libinfiniops.so")
        self.old = self.prepare_arm("old", self.old_sdk)
        self.new = self.prepare_arm("new", self.new_sdk)

    def library(self, prefix, name):
        path = self.root / prefix / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(f"{prefix}/{name}".encode())
        return path

    def prepare_arm(self, name, ops):
        out = self.root / f"graph-{name}"
        out.mkdir()
        (out / "exit").write_text("0\n")
        (out / "run.log").write_text(
            f"DEVICE ordinal=7 pci=0000:f5:00.0\nGRAPH nodes=3 edges=2\n{pair.COMPLETE}\n"
        )
        (out / "loader.42").write_text(
            "".join(f"      42:\tcalling init: {library.as_posix()}\n"
                    for library in (ops, *self.stack.values()))
        )
        for filename, values in pair.expected_replays():
            (out / filename).write_bytes(struct.pack("<4f", *values))
        return out

    def verify(self, **options):
        return pair.compare(self.root, gpu=7, bdf="0000:f5:00.0",
                            old_ops=self.old_sdk, new_ops=self.new_sdk,
                            old_digest=pair.sha256_file(self.old_sdk),
                            new_digest=pair.sha256_file(self.new_sdk), **options)

    def test_complete_pair_matches(self):
        result = self.verify()
        self.assertEqual(result["status"], "HYGON_EXPLICIT_MIXED_GRAPH_PAIR_MATCHED")
        self.assertEqual(len(result["replay_sha256"]), 6)
        self.assertEqual(result["old"]["graph"], {"nodes": 3, "edges": 2})
        self.assertFalse(result["infinilm_graph_qualified"])
        self.assertFalse(result["infini_rt_path_verified"])

    def test_cli_preserves_existing_receipt(self):
        command = [
            sys.executable, "-B", pair.__file__, "--run-dir", str(self.root), "--gpu", "7",
            "--pci-bdf", "0000:f5:00.0", "--old-ops", str(self.old_sdk),
            "--new-ops", str(self.new_sdk), "--old-ops-sha256", pair.sha256_file(self.old_sdk),
            "--new-ops-sha256", pair.sha256_file(self.new_sdk),
        ]
        first = subprocess.run(command, capture_output=True, text=True, timeout=20)
        self.assertEqual(first.returncode, 0, first.stderr)
        report = self.root / "hygon-mixed-graph-pair.json"
        before = report.read_bytes()
        self.assertEqual(json.loads(before)["status"], "HYGON_EXPLICIT_MIXED_GRAPH_PAIR_MATCHED")
        second = subprocess.run(command, capture_output=True, text=True, timeout=20)
        self.assertNotEqual(second.returncode, 0)
        self.assertEqual(report.read_bytes(), before)

    def test_rejects_old_sdk_loaded_in_candidate(self):
        trace = self.new / "loader.42"
        trace.write_text(trace.read_text().replace(self.new_sdk.as_posix(), self.old_sdk.as_posix()))
        with self.assertRaisesRegex(ValueError, "loaded Ops differs"):
            self.verify()

    def test_rejects_another_blas_initialization(self):
        other = self.library("outside-stack", "libcublas.so.12")
        with (self.new / "loader.42").open("a") as trace:
            trace.write(f"      42:\tcalling init: {other.as_posix()}\n")
        with self.assertRaisesRegex(ValueError, "exactly one libcublas"):
            self.verify()

    def test_rejects_changed_shared_lib_bytes(self):
        self.stack["libinfinirt.so"].write_bytes(b"wrong RT bytes")
        with self.assertRaisesRegex(ValueError, "unlocked libinfinirt"):
            self.verify()

    def test_requires_fixed_openmp_only_when_loaded(self):
        openmp = self.library("dtk", "libomp.so")
        digest = pair.sha256_file(openmp)
        with self.assertRaisesRegex(ValueError, "expected exactly one libomp"):
            self.verify(openmp_digest=digest)
        for arm in (self.old, self.new):
            with (arm / "loader.42").open("a") as trace:
                trace.write(f"      42:\tcalling init: {openmp.as_posix()}\n")
        with self.assertRaisesRegex(ValueError, "OpenMP requires a fixed DTK hash"):
            self.verify()
        report = self.verify(openmp_digest=digest)
        self.assertEqual(report["candidate"]["libraries"]["libomp.so"]["sha256"], digest)
        openmp.write_bytes(b"different OpenMP build")
        with self.assertRaisesRegex(ValueError, "unlocked libomp"):
            self.verify(openmp_digest=digest)

    def test_runtime_lock_checks_real_path_and_bytes_in_both_arms(self):
        hip = self.library("dtk", "libgalaxyhip.so.6")
        name = "libgalaxyhip.so"
        lock = json.dumps({name: {"path": str(hip), "sha256": pair.sha256_file(hip)}}).encode()
        for arm in (self.old, self.new):
            with (arm / "loader.42").open("a") as trace:
                trace.write(f"      42:\tcalling init: {hip.as_posix()}\n")
        result = self.verify(runtime_lock_data=lock)
        for arm in ("old", "candidate"):
            self.assertEqual(result[arm]["vendor_libraries"][name]["path"], str(hip))
        other = self.library("outside-stack", hip.name)
        other.write_bytes(hip.read_bytes())
        trace = self.new / "loader.42"
        trace.write_text(trace.read_text().replace(hip.as_posix(), other.as_posix()))
        with self.assertRaisesRegex(ValueError, "differs from the frozen path"):
            self.verify(runtime_lock_data=lock)
        trace.write_text(trace.read_text().replace(other.as_posix(), hip.as_posix()))
        hip.write_bytes(b"changed vendor library")
        with self.assertRaisesRegex(ValueError, "differs from the frozen SHA-256"):
            self.verify(runtime_lock_data=lock)

    def test_runtime_lock_rejects_missing_library(self):
        hip = self.library("dtk", "libgalaxyhip.so.6")
        lock = json.dumps({"libgalaxyhip.so": {
            "path": str(hip), "sha256": pair.sha256_file(hip),
        }}).encode()
        with self.assertRaisesRegex(ValueError, "Expected one mapped vendor library"):
            self.verify(runtime_lock_data=lock)

    def test_rejects_another_device(self):
        log = self.new / "run.log"
        log.write_text(log.read_text().replace("0000:f5:00.0", "0000:f6:00.0"))
        with self.assertRaisesRegex(ValueError, "wrong physical DCU"):
            self.verify()

    def test_rejects_nonzero_exit_with_success_log(self):
        (self.new / "exit").write_text("134\n")
        with self.assertRaisesRegex(ValueError, "did not exit successfully"):
            self.verify()

    def test_rejects_changed_graph_counts_with_identical_replays(self):
        log = self.new / "run.log"
        original = log.read_text()
        for topology in ("nodes=4 edges=2", "nodes=3 edges=3"):
            with self.subTest(topology=topology):
                log.write_text(original.replace("nodes=3 edges=2", topology))
                with self.assertRaisesRegex(ValueError, "changed captured Graph counts"):
                    self.verify()

    def test_rejects_identical_bad_replays(self):
        for arm in (self.old, self.new):
            (arm / "rms-0.bin").write_bytes(struct.pack("<4f", 0., 0., 0., 0.))
        with self.assertRaisesRegex(ValueError, "differs from independent reference"):
            self.verify()

    def test_rejects_bit_drift_even_inside_reference_tolerance(self):
        r = self.new / "rms-1.bin"
        payload = bytearray(r.read_bytes())
        payload[0] ^= 1
        r.write_bytes(payload)
        with self.assertRaisesRegex(ValueError, "changed device Graph replay bytes"):
            self.verify()

    def test_fused_rms_is_explicit_and_rejects_matched_bad_outputs(self):
        with self.assertRaisesRegex(ValueError, "incomplete Graph or fused RMS trace"):
            self.verify(fused_rms_rebind=True)
        cases = list(pair.expected_fused_rms_rebind())
        for arm in (self.old, self.new):
            with (arm / "run.log").open("a") as log:
                log.write(f"{pair.FUSED_RMS_COMPLETE}\n")
            for filename, values, _ in cases:
                (arm / filename).write_bytes(struct.pack(f"<{len(values)}f", *values))
        self.assertTrue(self.verify(fused_rms_rebind=True)["legacy_fused_rms_rebind_verified"])

        filename, values, _ = cases[0]
        for index, wrong_value in ((0, values[0] * 3 / (126 ** .5)), (2, 0.0)):
            with self.subTest(index=index):
                bad = list(values)
                bad[index] = wrong_value
                for arm in (self.old, self.new):
                    (arm / filename).write_bytes(struct.pack(f"<{len(values)}f", *bad))
                with self.assertRaisesRegex(ValueError, "differs from independent fused RMS reference"):
                    self.verify(fused_rms_rebind=True)


if __name__ == "__main__":
    unittest.main()
