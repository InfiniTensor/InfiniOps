from contextlib import nullcontext
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import run_hygon_mixed_graph as graph


class HygonMixedGraphRunnerTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        self.cuda = {
            name: self.file(root / "dtk" / "lib64" / name, name.encode())
            for name in ("libcudart.so.12", "libcublas.so.12")
        }
        self.rt = b"the frozen RT"
        rt = self.file(root / "reference" / "libinfinirt.so", self.rt)
        ccl = self.file(root / "reference" / "libinfiniccl.so", b"the frozen CCL")
        lock = {name: graph.sha256_file(path) for name, path in self.cuda.items()}
        lock.update({path.name: graph.sha256_file(path) for path in (rt, ccl)})
        stack = self.file(root / "input-stack.json", json.dumps(lock).encode())
        self.args = SimpleNamespace(
            root=root, output=root / "receipt", dtk_cuda_root=root / "dtk",
            runtime_library_dir=[], stack_lock=stack, runtime_lock=None, gpu=0,
            pci_bdf="0000:f5:00.0", lock_dir=root, idle_vram_mib=3, hy_smi="hy-smi",
            dtk_openmp_sha256=None, fused_rms_rebind=False,
        )
        self.ops = {}
        self.consumers = {}
        for arm in ("old", "new"):
            self.file(root / arm / "lib" / "libinfinirt.so", self.rt)
            ops = self.file(root / arm / "lib" / "libinfiniops.so", f"{arm} Ops".encode())
            consumer = self.file(root / arm / "probe", f"{arm} executable".encode())
            setattr(self.args, f"{arm}_ops", ops)
            setattr(self.args, f"{arm}_ops_sha256", graph.sha256_file(ops))
            setattr(self.args, f"{arm}_consumer", consumer)
            setattr(self.args, f"{arm}_consumer_sha256", graph.sha256_file(consumer))
            self.ops[arm] = ops
            self.consumers[arm] = consumer
        self.smi_card = {"card7": {"PCI Bus": "0000:F5:00.0", "HCU use (%)": "0.0",
                                   "vram Total Used Memory (MiB)": "2"}}
        self.smi_calls = []
        self.workers = []
        self.busy_for_new = False
        self.no_devices = False
        self.worker_exit = 0
        self.new_loaded_rt = None

    @staticmethod
    def file(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def process(self, command, *, cwd, env, stdout=None, stderr=None, **unused):
        self.assertEqual(cwd, self.args.output)
        for name in ("LD_PRELOAD", "LD_AUDIT"):
            self.assertNotIn(name, env)
        if command[0] == "hy-smi":
            self.assertNotIn("LD_DEBUG", env)
            self.smi_calls.append(command)
            if self.no_devices:
                return SimpleNamespace(returncode=1, stdout="", stderr="No DRM devices available.")
            report = self.smi_card
            if self.busy_for_new and len(self.smi_calls) == 5:
                report = {"card7": {**report["card7"], "HCU use (%)": "1"}}
            return SimpleNamespace(returncode=0, stdout=json.dumps(report), stderr="")

        arm = Path(command[0]).parent.name
        self.workers.append(arm)
        self.assertEqual(command[:3], [str(self.consumers[arm]), "0", "0000:f5:00.0"])
        out = Path(command[3])
        ops = self.ops[arm]
        search_dirs = env["LD_LIBRARY_PATH"].split(graph.os.pathsep)
        self.assertEqual(search_dirs[0], str(ops.parent))
        self.assertEqual(env["LD_DEBUG_OUTPUT"], str(out / "loader"))
        if self.worker_exit:
            stderr.write(b"capture failed")
            return SimpleNamespace(returncode=self.worker_exit)
        stdout.write(f"DEVICE ordinal=0 pci=0000:f5:00.0\nGRAPH nodes=3 edges=2\n{graph.pair.COMPLETE}\n".encode())
        if self.args.fused_rms_rebind:
            self.assertEqual(command[4:], ["--fused-rms-rebind"])
            stdout.write(f"{graph.pair.FUSED_RMS_COMPLETE}\n".encode())
            for filename, values, _ in graph.pair.expected_fused_rms_rebind():
                (out / filename).write_bytes(struct.pack(f"<{len(values)}f", *values))
        runtime_candidates = (Path(folder) / "libinfinirt.so" for folder in search_dirs)
        rt = next(path for path in runtime_candidates if path.is_file())
        if arm == "new" and self.new_loaded_rt:
            rt = self.new_loaded_rt
        paths = [ops, rt, *self.cuda.values()]
        (out / "loader.42").write_text(
            "".join(f"42:\tcalling init: {path.as_posix()}\n" for path in paths), encoding="utf-8")
        for filename, values in graph.pair.expected_replays():
            (out / filename).write_bytes(struct.pack("<4f", *values))
        return SimpleNamespace(returncode=0)

    def run_pair(self):
        with (patch.object(graph.admission, "card_lock", return_value=nullcontext()) as lock,
              patch.object(graph.time, "sleep"),
              patch.object(graph.subprocess, "run", side_effect=self.process),
              patch.dict(graph.os.environ, {"LD_PRELOAD": "unexpected.so", "LD_AUDIT": "unexpected.so"})):
            report = graph.run_pair(self.args)
        lock.assert_called_once_with(self.args.lock_dir, self.args.pci_bdf)
        return report

    def test_complete_pair_records_smi_card_from_bdf(self):
        report = self.run_pair()
        self.assertEqual(self.workers, ["old", "new"])
        self.assertEqual(self.smi_calls[0], ["hy-smi", "--showbus", "--json"])
        self.assertTrue(all(command[:3] == ["hy-smi", "-d", "7"] for command in self.smi_calls[1:]))
        self.assertEqual(len(report["smi_evidence_sha256"]), 7)
        self.assertEqual(report["smi_card"], 7)
        self.assertEqual(report["device"]["ordinal"], 0)
        self.assertFalse(report["performance_qualified"])
        self.assertEqual(len(report["replay_sha256"]), 6)

    def test_optional_fused_rms_case_runs_and_is_attested_in_both_arms(self):
        self.args.fused_rms_rebind = True
        report = self.run_pair()
        self.assertEqual(self.workers, ["old", "new"])
        self.assertTrue(report["legacy_fused_rms_rebind_verified"])
        self.assertEqual(len(report["legacy_fused_rms_rebind_sha256"]), 4)

    def test_candidate_uses_separately_installed_locked_runtime(self):
        candidate_rt = self.ops["new"].parent / "libinfinirt.so"
        candidate_rt.unlink()
        standalone_rt = self.args.root / "reference" / "libinfinirt.so"
        self.args.runtime_library_dir = [standalone_rt.parent]

        report = self.run_pair()
        preflight = json.loads((self.args.output / "preflight.json").read_text(encoding="utf-8"))
        self.assertTrue(report["infini_rt_path_verified"])
        self.assertEqual(preflight["arms"]["new"]["infini_rt"], str(standalone_rt))
        self.assertEqual(report["candidate"]["libraries"]["libinfinirt.so"]["path"], str(standalone_rt))
        old_rt = self.ops["old"].parent / "libinfinirt.so"
        self.assertEqual(report["old"]["libraries"]["libinfinirt.so"]["path"], str(old_rt))

    def test_wrong_higher_priority_runtime_stops_before_device_admission(self):
        (self.ops["new"].parent / "libinfinirt.so").write_bytes(b"wrong RT")
        self.args.runtime_library_dir = [self.args.root / "reference"]

        with self.assertRaisesRegex(ValueError, "Wrong InfiniRT"):
            self.run_pair()
        self.assertFalse(self.smi_calls)
        self.assertFalse(self.args.output.exists())

    def test_identical_runtime_from_unexpected_path_cannot_pass(self):
        self.new_loaded_rt = self.file(self.args.root / "elsewhere" / "libinfinirt.so", self.rt)

        with self.assertRaisesRegex(ValueError, "loaded InfiniRT differs from the preflight path"):
            self.run_pair()
        self.assertEqual(self.workers, ["old", "new"])
        self.assertFalse((self.args.output / "hygon-mixed-graph-pair.json").exists())
        with self.assertRaisesRegex(ValueError, "loaded InfiniRT differs from the preflight path"):
            graph.pair.compare(self.args.output, gpu=self.args.gpu, bdf=self.args.pci_bdf,
                               old_ops=self.args.old_ops, new_ops=self.args.new_ops,
                               old_digest=self.args.old_ops_sha256, new_digest=self.args.new_ops_sha256)

    def test_busy_between_arms_never_runs_candidate(self):
        self.busy_for_new = True
        with self.assertRaisesRegex(ValueError, "outside its idle baseline"):
            self.run_pair()
        self.assertEqual(self.workers, ["old"])
        self.assertTrue((self.args.output / "new-before-1.json").is_file())
        self.assertFalse((self.args.output / "hygon-mixed-graph-pair.json").exists())

    def test_rejects_missing_device_before_launching_either_arm(self):
        self.no_devices = True
        with self.assertRaisesRegex(ValueError, "Hygon SMI failed"):
            self.run_pair()
        self.assertFalse(self.workers)
        self.assertTrue((self.args.output / "smi-bus-map.json").is_file())
        self.assertFalse((self.args.output / "hygon-mixed-graph-pair.json").exists())

    def test_failed_baseline_retains_stderr_and_exit_without_candidate(self):
        self.worker_exit = 4
        with self.assertRaisesRegex(ValueError, "old: Graph process exited 4"):
            self.run_pair()
        self.assertEqual(self.workers, ["old"])
        self.assertEqual((self.args.output / "graph-old" / "exit").read_text().strip(), "4")
        self.assertEqual((self.args.output / "graph-old" / "stderr.log").read_bytes(), b"capture failed")
        self.assertFalse((self.args.output / "hygon-mixed-graph-pair.json").exists())

    def test_rejects_modified_reference_ops_before_any_device_query(self):
        self.ops["old"].write_bytes(b"modified")
        with self.assertRaisesRegex(ValueError, "old: Ops differs"):
            self.run_pair()
        self.assertFalse(self.smi_calls)
        self.assertFalse(self.args.output.exists())

    def test_rejects_swapped_consumers_before_any_device_query(self):
        self.args.old_consumer, self.args.new_consumer = self.args.new_consumer, self.args.old_consumer
        with self.assertRaisesRegex(ValueError, "old: Graph consumer differs from the frozen build"):
            self.run_pair()
        self.assertFalse(self.smi_calls)
        self.assertFalse(self.args.output.exists())

    def test_rejects_modified_candidate_consumer_before_any_device_query(self):
        self.consumers["new"].write_bytes(b"modified executable")
        with self.assertRaisesRegex(ValueError, "new: Graph consumer differs from the frozen build"):
            self.run_pair()
        self.assertFalse(self.smi_calls)
        self.assertFalse(self.args.output.exists())

    def test_dtk_soname_symlink_hashes_the_actual_library(self):
        soname = self.cuda["libcudart.so.12"]
        target = soname.with_name("libcudart.so.12.6.77")
        soname.rename(target)
        try:
            soname.symlink_to(target.name)
        except OSError as error:
            self.skipTest(f"Symlink creation is unavailable: {error}")
        self.assertEqual(self.run_pair()["old"]["libraries"]["libcudart.so"]["path"], str(target))


if __name__ == "__main__":
    unittest.main()
