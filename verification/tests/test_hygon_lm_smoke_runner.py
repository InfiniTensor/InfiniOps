from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from tools import run_hygon_lm_smoke as smoke


class HygonSmokeRunnerTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        libdir = self.root / "lib64"
        libdir.mkdir()
        self.stack = {}
        for name in ("libcudart.so.12", "libcublas.so.12"):
            (libdir / name).write_bytes(name.encode())
            self.stack[name] = hashlib.sha256(name.encode()).hexdigest()
        self.args = SimpleNamespace(
            run_dir=self.root, output=self.root / "pair", dtk_cuda_root=self.root,
            runtime_library_dir=[], pci_bdf="0000:f5:00.0", gpu=7, graph=False, lock_dir=self.root,
            ops={}, hy_smi="hy-smi", idle_vram_mib=4, runtime_lock=None,
        )

    def test_smi_resolves_by_pci_address_and_rejects_missing_or_ambiguous_cards(self):
        device = {"PCI Bus": "0000:F5:00.0"}
        report = {"card2": {"PCI Bus": "0000:f6:00.0"}, "card7": device}
        self.assertEqual(smoke.find_smi_card(report, "0000:f5:00.0"), 7)
        for bad in ([], {}, {**report, "card8": device}):
            with self.subTest(report=bad), self.assertRaises(ValueError):
                smoke.find_smi_card(bad, "0000:f5:00.0")

    def test_admission_checks_physical_identity_and_occupancy(self):
        card = {"PCI Bus": "0000:F5:00.0", "HCU use (%)": "0.0",
                "vram Total Used Memory (MiB)": "2"}
        smoke.require_idle({"card7": card}, 7, "0000:f5:00.0", 4)
        for change in ({"PCI Bus": "0000:f6:00.0"}, {"HCU use (%)": "1"},
                       {"HCU use (%)": "NaN"}, {"vram Total Used Memory (MiB)": "64"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                smoke.require_idle({"card7": {**card, **change}}, 7, "0000:f5:00.0", 4)
        with self.assertRaisesRegex(ValueError, "did not report"):
            smoke.require_idle({"card6": card}, 7, "0000:f5:00.0", 4)

    def test_busy_between_arms_cannot_start_candidate(self):
        samples = Mock(side_effect=[None, None, None, ValueError("card became busy")])
        with (patch.object(smoke.pair, "preflight", return_value={}),
              patch.object(smoke.pair, "verify_fixture", return_value="fixed fixture"),
              patch.object(smoke.pair, "load_hygon_stack_lock", return_value=(self.stack, "fixed stack")),
              patch.object(smoke, "card_lock", return_value=nullcontext()),
              patch.object(smoke, "query_smi", return_value={"card7": {"PCI Bus": "0000:f5:00.0"}}),
              patch.object(smoke, "snapshot", samples),
              patch.object(smoke.time, "sleep"),
              patch.object(smoke, "_run", return_value={"returncode": 0}) as run):
            with self.assertRaisesRegex(ValueError, "card became busy"):
                smoke.run_pair(self.args)
        self.assertEqual([call.args[1] for call in samples.call_args_list],
                         ["old-before-1", "old-before-2", "old-after", "new-before-1"])
        run.assert_called_once()
        self.assertEqual(run.call_args.kwargs["log_path"], self.args.output / "old-smoke.log")
        self.assertFalse((self.args.output / "pair.json").exists())

    def test_pairs_runtime_ordinal_zero_with_smi_card_seven(self):
        card = {"PCI Bus": "0000:f5:00.0", "HCU use (%)": "0",
                "vram Total Used Memory (MiB)": "2"}
        smi = SimpleNamespace(returncode=0, stdout=json.dumps({"card7": card}), stderr="")
        self.args.graph = True
        self.args.gpu = 0
        self.args.runtime_lock = self.root / "vendor-runtime.json"
        self.args.runtime_lock.write_text(json.dumps({"libcudart.so": {
            "path": str(self.root / "lib64/libcudart.so.12"), "sha256": self.stack["libcudart.so.12"],
        }}))
        runtime_lock_data = self.args.runtime_lock.read_bytes()
        arm_keys = ("wheel_sha256", "installed_manifest_sha256")
        installations = {
            arm: {key: f"{arm}-{key}" for key in arm_keys} for arm in ("old", "new")
        }
        compared = {key: {arm: data[key] for arm, data in installations.items()} for key in arm_keys}
        compared.update(fixture_manifest_sha256="fixed fixture",
                        device_admission={"stack_lock_sha256": "fixed stack"},
                        vendor_runtime_lock_sha256=hashlib.sha256(runtime_lock_data).hexdigest())
        with (patch.object(smoke.pair, "preflight",
                           return_value={"arms": installations, "stack_lock_sha256": "fixed stack"}),
              patch.object(smoke.pair, "verify_fixture", return_value="fixed fixture"),
              patch.object(smoke.pair, "load_hygon_stack_lock", return_value=(self.stack, "fixed stack")),
              patch.object(smoke, "card_lock", return_value=nullcontext()),
              patch.object(smoke.subprocess, "run", return_value=smi) as smi_run,
              patch.object(smoke.time, "sleep"),
              patch.object(smoke, "_run", return_value={"returncode": 0}) as run,
              patch.object(smoke.pair, "compare", return_value=compared) as compare):
            result = smoke.run_pair(self.args)
        compare.assert_called_once_with(self.root, self.args.output, gpu=0, bdf="0000:f5:00.0",
                                        graph=True, expected_ops={})
        self.assertEqual(run.call_count, 2)
        self.assertEqual(smi_run.call_args_list[0].args[0], ["hy-smi", "--showbus", "--json"])
        self.assertEqual(smi_run.call_count, 7)
        for call in smi_run.call_args_list[1:]:
            self.assertEqual(call.args[0][:3], ["hy-smi", "-d", "7"])
            self.assertEqual(call.kwargs["env"]["LD_LIBRARY_PATH"], str(self.root / "lib64"))
            self.assertNotIn("LD_PRELOAD", call.kwargs["env"])
        for arm, call in zip(("old", "new"), run.call_args_list):
            self.assertIn("--graph", call.args[0])
            self.assertEqual(call.args[0][call.args[0].index("--gpu") + 1], "0")
            self.assertIn(str(self.root / f"{arm}-site"), call.args[0])
            self.assertEqual(Path(call.args[0][call.args[0].index("--hygon-runtime-lock") + 1]).read_bytes(),
                             runtime_lock_data)
            self.assertEqual((self.args.output / f"{arm}-smoke.exit").read_text().strip(), "0")
        self.assertEqual(len(result["idle_snapshot_sha256"]), 6)
        self.assertEqual(result["smi_admission"]["smi_card"], 7)
        self.assertEqual(result["smi_admission"]["pci_bdf"], "0000:f5:00.0")
        self.assertTrue((self.args.output / "pair.json").is_file())
