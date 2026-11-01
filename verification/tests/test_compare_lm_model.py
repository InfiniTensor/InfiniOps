import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location(
    "compare_lm_model",
    Path(__file__).resolve().parents[1] / "tools/compare_lm_model.py",
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class CompareModelTests(unittest.TestCase):
    def records(self):
        baseline = {
            "status": "REPRESENTATIVE_FUNCTIONAL_COMPLETED",
            "command": {"returncode": 0},
            "inputs_before": {"model": "same", "environment": "same"},
            "inputs_after": {"model": "same", "environment": "same"},
            "config": {
                "label": "baseline",
                "new_tokens": 2,
                "graph": True,
                "tensor_parallel_size": 1,
            },
            "result": {
                "steps": [{"index": 0}, {"index": 1}],
                "generated_token_ids": [1, 2],
                "prompt_token_ids": [3],
                "hardware_graph_observed_for_all_decode": True,
            },
        }
        candidate = copy.deepcopy(baseline)
        candidate["config"]["label"] = "candidate"
        return baseline, candidate

    def test_incomplete_records_cannot_zip_truncate_to_match(self):
        a, b = self.records()
        b["result"]["steps"].pop()
        with self.assertRaisesRegex(ValueError, "Missing"):
            MODULE.comparable(a, b)

    def test_changed_tp_or_inputs_are_not_comparable(self):
        a, b = self.records()
        MODULE.comparable(a, b)
        b["config"]["tensor_parallel_size"] = 2
        with self.assertRaisesRegex(ValueError, "settings"):
            MODULE.comparable(a, b)
        a, b = self.records()
        b["inputs_after"]["model"] = "changed"
        with self.assertRaisesRegex(ValueError, "immutability"):
            MODULE.comparable(a, b)

    def test_failed_execution_or_graph_fallback_is_rejected(self):
        a, b = self.records()
        b["command"]["returncode"] = 1
        with self.assertRaisesRegex(ValueError, "completed"):
            MODULE.comparable(a, b)
        a, b = self.records()
        b["result"]["hardware_graph_observed_for_all_decode"] = False
        with self.assertRaisesRegex(ValueError, "fallback"):
            MODULE.comparable(a, b)

    def write_case(self, root, record):
        root.mkdir()
        native = root / "wheel-extracted/infinilm/_lib"
        native.mkdir(parents=True)
        files = {}
        for name in (
            "libinfinirt.so",
            "libinfiniccl.so",
            "sampling.so",
            "libtvm_ffi.so",
        ):
            data = name.encode()
            (native / name).write_bytes(data)
            files["infinilm/_lib/" + name] = hashlib.sha256(data).hexdigest()
        (root / "wheel.manifest.json").write_text(json.dumps({"native_files": files}))
        record["result"]["loaded_libraries"] = {
            "external_runtime_files": {"/external/libnccl.so.2": "fixed"}
        }
        for step in record["result"]["steps"]:
            name = f"logits-{step['index']:03d}.npy"
            data = str(step["index"]).encode()
            (root / name).write_bytes(data)
            step.update(
                logits_file=name, logits_sha256=hashlib.sha256(data).hexdigest()
            )
        (root / "report.json").write_text(json.dumps(record))

    def test_actual_logits_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            a, b = self.records()
            self.write_case(root / "a", a)
            self.write_case(root / "b", b)
            self.assertEqual(
                MODULE.compare(root / "a", root / "b")["status"],
                "REPRESENTATIVE_BITWISE_EQUAL",
            )
            (root / "b/logits-001.npy").write_bytes(b"modified")
            with self.assertRaisesRegex(ValueError, "logits bytes"):
                MODULE.compare(root / "a", root / "b")

    def test_different_shared_runtime_is_not_an_ops_only_comparison(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            a, b = self.records()
            self.write_case(root / "a", a)
            self.write_case(root / "b", b)
            (root / "b/wheel-extracted/infinilm/_lib/libinfiniccl.so").write_bytes(
                b"other CCL"
            )
            manifest = json.loads((root / "b/wheel.manifest.json").read_text())
            manifest["native_files"]["infinilm/_lib/libinfiniccl.so"] = hashlib.sha256(
                b"other CCL"
            ).hexdigest()
            (root / "b/wheel.manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "identical RT/CCL"):
                MODULE.compare(root / "a", root / "b")


if __name__ == "__main__":
    unittest.main()
