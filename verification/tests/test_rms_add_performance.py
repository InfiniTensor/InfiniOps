import copy
import importlib.util
from pathlib import Path
import sys
import unittest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
spec = importlib.util.spec_from_file_location(
    "rms_screen", TOOLS / "screen_rms_add_performance.py"
)
screen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(screen)


def rows(device="cpu", modern=False):
    result = []
    call = "functional" if modern else "call"
    for fixture, count in screen.FIXTURES.items():
        result.append(
            {
                "kind": "initialization",
                "device": device,
                "fixture": fixture,
                "workspace_bytes": 0,
                "provider_id": "lm.native."
                + ("cpu" if device == "cpu" else "nvidia")
                + ".rms_norm.0:contracthash",
                "legacy_slot": 0,
            }
        )
        entries = (
            [(call, "cpu_complete", count), ("prepared", "cpu_complete", count)]
            if device == "cpu"
            else [
                (p, c, n)
                for c, n in (("batch", 4000), ("per_call_sync", 1000))
                for p in (call, "prepared")
            ]
        )
        entries.append(("prepare", "host_prepare", 256))
        for path, completion, iterations in entries:
            result.append(
                {
                    "kind": "measurement",
                    "device": device,
                    "fixture": fixture,
                    "path": path,
                    "completion": completion,
                    "iterations": iterations,
                    "warmup_iterations": 16 if path == "prepare" else 200,
                    "output_verified": True,
                    "checksum": 9.5,
                    "host_loop_ns_per_op": 100.0,
                    "completed_ns_per_op": 101.0,
                }
            )
    return result


class ScreeningTests(unittest.TestCase):
    def test_full_legacy_and_modern_roles_align_but_raw_retains_names(self):
        for device, size in (("cpu", 12), ("gpu", 20)):
            old = screen.rms_metrics(rows(device), device, False)
            modern_rows = rows(device, True)
            modern = screen.rms_metrics(modern_rows, device, True)
            self.assertEqual(old, modern)
            self.assertEqual(len(modern), size)
            self.assertIn("functional", {r.get("path") for r in modern_rows})

    def test_partial_unsupported_duplicate_and_nonfinite_cannot_pass(self):
        valid = rows()
        variants = [valid[:-1], valid + [copy.deepcopy(valid[-1])]]
        for field, value in (
            ("iterations", 1),
            ("output_verified", False),
            ("checksum", float("nan")),
            ("completed_ns_per_op", float("inf")),
            ("host_loop_ns_per_op", 0),
            ("device", "gpu"),
            ("fixture", "wrong"),
            ("path", "unsupported"),
        ):
            changed = copy.deepcopy(valid)
            changed[1][field] = value
            variants.append(changed)
        for variant in variants:
            with self.assertRaises(ValueError):
                screen.rms_metrics(variant, "cpu", False)
        with self.assertRaises(ValueError):
            screen.rms_metrics(valid, "cpu", True)

    def test_add_accepts_unchanged_record_protocol_and_rejects_missing(self):
        original = [
            {
                "kind": "measurement",
                "device": "cpu",
                "path": path,
                "completion": "cpu_complete",
                "elements": 64,
                "iterations": 50000,
                "output_verified": True,
                "host_loop_ns_per_op": 500.0,
                "completed_ns_per_op": 501.0,
            }
            for path in ("call", "prepared")
        ]
        self.assertEqual(len(screen.add_metrics(original, "cpu")), 4)
        with self.assertRaises(ValueError):
            screen.add_metrics(original[:-1], "cpu")

    def test_summary_preserves_every_outlier_and_separates_modern(self):
        pairs = []
        for index in range(10):
            pairs.append(
                {
                    label: {"metric": 100.0}
                    for label in (
                        "add_old",
                        "add_new",
                        "rms_old",
                        "rms_new",
                        "rms_modern",
                    )
                }
            )
        pairs[2]["rms_modern"]["metric"] = 10000.0
        result = screen.summaries(pairs)
        self.assertEqual(len(result), 4)
        metric = result["rms_candidate_modern_over_old_legacy"]["metric"]
        self.assertEqual(len(metric["candidate_ns_per_op"]), 10)
        self.assertEqual(metric["candidate_ns_per_op"][2], 10000.0)
        self.assertEqual(
            result["rms_candidate_legacy_over_old_legacy"]["metric"][
                "pairs_candidate_slower"
            ],
            0,
        )


if __name__ == "__main__":
    unittest.main()
