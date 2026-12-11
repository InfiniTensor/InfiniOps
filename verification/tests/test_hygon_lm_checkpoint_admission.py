import ctypes
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from tools import probe_metax_lm_checkpoint as probe
from tools import verify_hygon_lm_pair as pair


class HygonCheckpointAdmissionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cuda_root = Path(temp.name).resolve() / "fixed DTK"
        libdir = self.cuda_root / "lib64"
        libdir.mkdir(parents=True)
        self.lib = libdir / "libcudart.so.12"
        self.lib.write_bytes(b"fixed DTK fixture")
        self.blas = self.lib.with_name("libcublas.so.12")
        self.blas.write_bytes(b"fixed DTK BLAS fixture")
        self.shared = {"libinfinirt.so": "a" * 64, "libinfiniccl.so": "b" * 64}
        self.lock = {
            **self.shared,
            self.lib.name: hashlib.sha256(self.lib.read_bytes()).hexdigest(),
            self.blas.name: hashlib.sha256(self.blas.read_bytes()).hexdigest(),
        }
        self.runtime = Mock()
        loader = patch.object(probe.ctypes, "CDLL", return_value=self.runtime)
        self.loader = loader.start()
        self.addCleanup(loader.stop)

    def prepare_runtime(self, count, bdf, expected_index=7):
        def get_count(out):
            ctypes.cast(out, ctypes.POINTER(ctypes.c_int))[0] = count
            return 0

        def get_pci(out, size, index):
            self.assertGreaterEqual(size, len(bdf) + 1)
            self.assertEqual(index, expected_index)
            out.value = bdf.encode("ascii")
            return 0

        self.runtime.cudaGetDeviceCount.side_effect = get_count
        self.runtime.cudaDeviceGetPCIBusId.side_effect = get_pci

    def test_records_selected_card_and_runtime_identity(self):
        self.prepare_runtime(8, "0000:F5:00.0")
        with patch.object(probe, "mapped_paths", return_value={self.lib}):
            result = probe.verify_hygon_device(7, "0000:f5:00.0", cuda_root=self.cuda_root)
        self.assertEqual(result, {
            "visible_index": 7,
            "pci_bdf": "0000:f5:00.0",
            "runtime_path": str(self.lib),
            "runtime_sha256": hashlib.sha256(self.lib.read_bytes()).hexdigest(),
        })
        self.loader.assert_called_once_with(str(self.lib))

    def test_other_runtime_is_rejected_before_device_query(self):
        other = self.cuda_root.parent / "other" / "lib64" / self.lib.name
        other.parent.mkdir(parents=True)
        other.write_bytes(self.lib.read_bytes())
        for mapped in ({other}, {self.lib, other}):
            with self.subTest(mapped=mapped), patch.object(probe, "mapped_paths", return_value=mapped):
                with self.assertRaisesRegex(ValueError, "only the fixed DTK CUDA runtime"):
                    probe.verify_hygon_device(7, "0000:f5:00.0", cuda_root=self.cuda_root,
                                              locked_sha256=self.lock[self.lib.name])
        self.loader.assert_not_called()

    def test_wrong_card_or_index_is_rejected(self):
        with patch.object(probe, "mapped_paths", return_value={self.lib}):
            self.prepare_runtime(8, "0000:f6:00.0")
            with self.assertRaisesRegex(ValueError, "differs from the admitted PCI address"):
                probe.verify_hygon_device(7, "0000:f5:00.0", cuda_root=self.cuda_root)
            self.prepare_runtime(7, "0000:f5:00.0")
            self.runtime.cudaDeviceGetPCIBusId.reset_mock()
            with self.assertRaisesRegex(ValueError, "index is not visible"):
                probe.verify_hygon_device(7, "0000:f5:00.0", cuda_root=self.cuda_root)
            self.runtime.cudaDeviceGetPCIBusId.assert_not_called()

    def test_stack_lock_requires_all_four_hashes(self):
        path = self.lib.with_name("stack.lock.json")
        lock_bytes = json.dumps(self.lock).encode()
        path.write_bytes(lock_bytes)
        self.assertEqual(probe.load_hygon_stack_lock(path),
                         (self.lock, hashlib.sha256(lock_bytes).hexdigest()))
        for invalid in ({**self.lock, self.blas.name: "invalid"}, self.shared, []):
            with self.subTest(invalid=invalid):
                path.write_text(json.dumps(invalid), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Hygon stack lock requires exact"):
                    probe.load_hygon_stack_lock(path)

    def test_dtk_blas_must_be_the_exclusive_locked_mapping(self):
        other_blas = self.blas.parent / "other" / "libcublas.so.12"
        for mapped in ({self.lib}, {self.lib, self.blas, other_blas}):
            with self.subTest(mapped=mapped), patch.object(probe, "mapped_paths", return_value=mapped):
                with self.assertRaisesRegex(ValueError, "only the fixed DTK BLAS"):
                    probe.verify_hygon_dependencies(self.shared, self.lock, cuda_root=self.cuda_root)
        with patch.object(probe, "mapped_paths", return_value={self.lib, self.blas}):
            self.assertEqual(probe.verify_hygon_dependencies(self.shared, self.lock, cuda_root=self.cuda_root),
                             {"blas_path": str(self.blas), "blas_sha256": self.lock[self.blas.name]})
            self.blas.write_bytes(b"unexpected BLAS bytes")
            with self.assertRaisesRegex(ValueError, "DTK BLAS differs from the locked binary"):
                probe.verify_hygon_dependencies(self.shared, self.lock, cuda_root=self.cuda_root)
        self.loader.assert_not_called()

    def test_changed_rt_ccl_or_runtime_is_rejected_before_device_query(self):
        with patch.object(probe, "mapped_paths", return_value={self.lib, self.blas}):
            for name in self.shared:
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "differs from the Hygon stack"):
                    probe.verify_hygon_dependencies({**self.shared, name: "0" * 64}, self.lock,
                                                    cuda_root=self.cuda_root)
            with self.assertRaisesRegex(ValueError, "DTK CUDA runtime differs from the locked binary"):
                probe.verify_hygon_device(7, "0000:f5:00.0", cuda_root=self.cuda_root, locked_sha256="0" * 64)
        self.loader.assert_not_called()

    def test_nvidia_requires_frozen_runtime_and_a_single_device(self):
        digest = hashlib.sha256(self.lib.read_bytes()).hexdigest()
        with patch.object(probe, "mapped_paths", return_value={self.lib}):
            with self.assertRaisesRegex(ValueError, "differs from the locked binary"):
                probe.verify_cuda_runtime_device(self.lib, 0, "0000:f5:00.0", "NVIDIA",
                                                 single=True, locked_sha256="0" * 64)
            self.loader.assert_not_called()
            self.prepare_runtime(2, "0000:F5:00.0", expected_index=0)
            with self.assertRaisesRegex(ValueError, "exactly one visible device"):
                probe.verify_cuda_runtime_device(self.lib, 0, "0000:f5:00.0", "NVIDIA",
                                                 single=True, locked_sha256=digest)
            self.runtime.cudaDeviceGetPCIBusId.assert_not_called()
            self.prepare_runtime(1, "0000:F5:00.0", expected_index=0)
            result = probe.verify_cuda_runtime_device(self.lib, 0, "0000:f5:00.0", "NVIDIA",
                                                      single=True, locked_sha256=digest)
            self.assertEqual(result["pci_bdf"], "0000:f5:00.0")
            self.assertEqual(result["runtime_sha256"], digest)


class HygonCheckpointPairTest(unittest.TestCase):
    def test_optional_runtime_lock_requires_late_mapping_and_same_lock_on_both_arms(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            hip = root / "libgalaxyhip.so.5"
            hip.write_bytes(b"fixed HIP from test fixture")
            lock = {"libgalaxyhip.so": {"path": str(hip), "sha256": pair.sha256_file(hip)}}
            lock_path = root / pair.RUNTIME_LOCK_NAME
            lock_path.write_text(json.dumps(lock), encoding="utf-8")
            lock_sha256 = pair.sha256_file(lock_path)
            self.assertEqual(probe.verify_runtime_paths(set(), lock, allow_unloaded=True), {})
            with patch.object(probe, "mapped_runtime_paths", return_value=set()):
                with self.assertRaisesRegex(ValueError, "Expected one mapped vendor library"):
                    probe.finish_runtime_attestation(lock, lock_sha256, {})
            with patch.object(probe, "mapped_runtime_paths", return_value={str(hip)}):
                old = probe.finish_runtime_attestation(lock, lock_sha256, {})
                new = probe.finish_runtime_attestation(lock, lock_sha256, lock)
            workers = {"old": {"runtime_attestation": old}, "new": {"runtime_attestation": new}}
            self.assertEqual(pair.verify_worker_runtime_attestations(root, workers), {
                "vendor_runtime_lock_sha256": lock_sha256,
                "vendor_runtime_attestations": {"old": old, "new": new},
            })
            for change, error in (({"lock_sha256": "a" * 64}, "missing or changed"),
                                  ({"after_execution": {}}, "one mapped vendor library"),
                                  ({"at_import": {"libother.so": lock["libgalaxyhip.so"]}}, "differs from")):
                with self.subTest(change=change), self.assertRaisesRegex(ValueError, error):
                    pair.verify_worker_runtime_attestations(root, {
                        **workers, "new": {"runtime_attestation": {**new, **change}},
                    })
            lock_path.unlink()
            with self.assertRaisesRegex(ValueError, "without their frozen runtime lock"):
                pair.verify_worker_runtime_attestations(root, workers)

    def test_accepts_registered_eager_fallback_and_rejects_mismatched_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            smoke = root / "smoke"
            smoke.mkdir()
            model = root / "model"
            model.mkdir()
            config = b'{"model_type":"llama"}'
            (model / "config.json").write_bytes(config)
            files = {"config.json": hashlib.sha256(config).hexdigest()}
            fixture = pair.manifest_digest(files)
            (model / "fixture.lock.json").write_text(json.dumps({
                "files": files, "manifest_sha256": fixture,
            }))
            lock_path = root / "hygon-stack.lock.json"
            dtk = {name: "b" * 64 for name in probe.HYGON_STACK_LIBRARIES}
            for name in ("libinfinirt.so", "libinfiniccl.so"):
                dtk[name] = hashlib.sha256(name.encode()).hexdigest()
            lock_path.write_text(json.dumps(dtk))
            lock_hash = pair.sha256_file(lock_path)
            build_lock = pair.read_json(pair.BUILD_LOCK)
            inputs = {"source_lock_sha256": build_lock["source_lock_sha256"],
                      "dependencies_lock_sha256": build_lock["gitlink_lock_sha256"]}
            payload = struct.pack("<512f", *range(512))
            steps = [{"phase": "prefill" if i == 0 else "decode", "token": 511,
                      "logits_sha256": hashlib.sha256(payload).hexdigest(),
                      "execution_report": {"mode": "eager", "device_graph_segments": 0,
                                           "host_segments": 0, "operator_count": 0, "fallback_reason": ""}}
                     for i in range(5)]
            logits = payload * len(steps)
            ops = {}
            for arm in ("old", "new"):
                binary = {name: name.encode() for name in pair.LIBRARIES}
                binary["libinfiniops.so"] += arm.encode()
                libs = {name: hashlib.sha256(data).hexdigest() for name, data in binary.items()}
                ops[arm] = libs["libinfiniops.so"]
                sdk = {"files": {f"lib/{name}": digest for name, digest in libs.items()}}
                build = root / f"{arm}-lm"
                (build / "dist").mkdir(parents=True)
                filename = build / "dist" / "infinilm-0.1.0-cp312-cp312-linux_x86_64.whl"
                extension = b"\x7fELF native test fixture"
                with ZipFile(filename, "x") as zip_file:
                    zip_file.writestr("_infinilm.test.so", extension)
                    zip_file.writestr("infinilm/__init__.py", b"from _infinilm import InferenceEngine\n")
                    zip_file.writestr("infinilm-0.1.0.dist-info/RECORD", b"wheel record")
                    for name, content in binary.items():
                        zip_file.writestr(f"infinilm/_lib/{name}", content)
                    for name in ("LICENSE", "THIRD_PARTY.txt"):
                        zip_file.writestr(f"infinilm/licenses/InfiniOps/{name}", name)
                site = root / f"{arm}-site"
                with ZipFile(filename) as zip_file:
                    zip_file.extractall(site)
                (site / "infinilm-0.1.0.dist-info/RECORD").write_text("pip replaced the record")
                (build / "report.json").write_text(json.dumps({
                    "status": "BUILT_AND_IMPORTED", "lm_built": True,
                    "inputs_before": inputs, "inputs_after": inputs,
                    "work_sources_after": {"status": "verified", "manifest_sha256": "source"},
                    "environment_before": {}, "environment_after": {},
                    "sdk_before": sdk, "sdk_after": sdk, "wheel": pair.audit_wheel(filename, sdk["files"]),
                }))
                result = {"status": "COMPLETED", "locked_fixture": fixture, "libraries": libs,
                          "infinilm_extension_sha256": hashlib.sha256(extension).hexdigest(),
                          "workload": {"device": "hygon", "prompt_length": 1, "decode_steps": 4,
                                       "graph_requested": True, "paged": False, "sample": False},
                          "cache_length": 128,
                          "device_admission": {"pci_bdf": "0000:f5:00.0", "visible_index": 7,
                                               "stack_lock_sha256": lock_hash,
                                               "runtime_sha256": dtk["libcudart.so.12"],
                                               "blas_sha256": dtk["libcublas.so.12"]},
                          "cases": steps,
                          "logits_output": {"format": "<f", "shape": [5, 512],
                                            "sha256": hashlib.sha256(logits).hexdigest()}}
                records = [{"status": "STEP", **step} for step in steps] + [result]
                (smoke / f"{arm}-smoke.log").write_text("\n".join(map(json.dumps, records)))
                (smoke / f"{arm}-smoke.exit").write_text("0")
                (smoke / f"{arm}-logits.bin").write_bytes(logits)

            def compare():
                return pair.compare(root, smoke, gpu=7, bdf="0000:f5:00.0", graph=True,
                                    expected_ops=ops)

            report = compare()
            self.assertEqual(report["actual_modes"], ["eager"] * 5)
            self.assertFalse(report["all_decode_used_native_graph"])
            self.assertFalse(report["sdk_qualified"])

            preflight = pair.preflight(root, ops)
            self.assertEqual(preflight["status"], "HYGON_LM_SMOKE_PRODUCTS_VERIFIED")
            self.assertFalse(preflight["device_executed"])
            direct_url = root / "new-site/infinilm-0.1.0.dist-info/direct_url.json"
            direct_url.write_text('{"url":"file:///another/checkpoint/infinilm.whl"}')
            self.assertEqual(pair.preflight(root, ops), preflight)
            python_file = root / "new-site/infinilm/__init__.py"
            original = python_file.read_bytes()
            python_file.write_bytes(b"changed consumer")
            with self.assertRaisesRegex(ValueError, "installed file differs from wheel"):
                pair.preflight(root, ops)
            python_file.write_bytes(original)
            extra = python_file.with_name("shadow.py")
            extra.write_text("unexpected module")
            with self.assertRaisesRegex(ValueError, "unexpected installed payload"):
                pair.preflight(root, ops)
            extra.unlink()

            frozen_candidate = ops["new"]
            ops["new"] = ops["old"]
            with self.assertRaisesRegex(ValueError, "Ops differ from the frozen"):
                compare()
            ops["new"] = frozen_candidate
            (smoke / "new-smoke.exit").write_text("134")
            with self.assertRaisesRegex(ValueError, "worker did not exit successfully"):
                compare()
            (smoke / "new-smoke.exit").write_text("0")
            (smoke / "new-logits.bin").write_bytes(b"x" + logits[1:])
            with self.assertRaisesRegex(ValueError, "complete FP32 logits payload differs"):
                compare()

    def test_graph_telemetry_requires_consistent_mode_and_count_types(self):
        report = {"mode": "device_graph", "device_graph_segments": 1, "host_segments": 0,
                  "operator_count": 4, "fallback_reason": ""}
        pair.validate_execution_report(report)
        pair.validate_execution_report({**report, "mode": "mixed_graph", "host_segments": 1})
        for values in ({"host_segments": 1}, {"operator_count": 0}, {"device_graph_segments": True}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                pair.validate_execution_report({**report, **values})
