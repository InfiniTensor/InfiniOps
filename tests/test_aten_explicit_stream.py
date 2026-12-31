"""Runner manifests carry a JSON boolean, never a truthy string or number."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from aten_additional.capabilities import mutation_profile
from aten_pack.defaults import propose
from aten_pack.qualify import _observations, evaluate, joint_log
from check_provider_coverage import observations
from compare_runner_paths import paired
from qualification_fixture import runner_log

LIBRARY = "a" * 64
MISSING = object()
INVALID = (MISSING, None, False, 0, 1, 1.0, "true", "false", "1", [True], {"value": True})


def stream(lines, value):
    manifest = json.loads(lines[1])
    if value is MISSING:
        del manifest["explicit_stream"]
    else:
        manifest["explicit_stream"] = value
    return [lines[0], json.dumps(manifest), *lines[2:]]


class ExplicitStream(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pack = self.root / "trial"
        folder = self.pack / "suites/functional"
        folder.mkdir(parents=True)
        suite = dict(contract="infini.demo@1:Tensor.inplace",
                     cases=[dict(name="ok", self={"dtype": "float32"}),
                            dict(name="bad", self={"dtype": "float32"}, expect_reject="contract")])
        (folder / "demo.json").write_text(json.dumps(suite))

    def fixture(self, device):
        manifest = dict(device=device, torch="test", generated={"demo": "aten::demo(Tensor self) -> Tensor"},
                        trial=True, unavailable={})
        (self.pack / "manifest.json").write_text(json.dumps(manifest))
        return runner_log(self.pack, LIBRARY)

    def test_qualification_and_screening_check_every_runner(self):
        lines = self.fixture("metax")
        self.assertIn("demo", evaluate(self.pack, lines, "metax", LIBRARY, "test")["qualified"])
        for value in INVALID:
            bad = stream(lines, value)
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "explicit device stream"):
                    _observations(self.pack, bad, "metax", LIBRARY, "test")
                with self.assertRaisesRegex(ValueError, "explicit device stream"):
                    evaluate(self.pack, bad, "metax", LIBRARY, "test")
                with self.assertRaisesRegex(ValueError, "explicit device stream"):
                    evaluate(self.pack, lines, "metax", LIBRARY, "test", additional=[bad], screen=True)

    def test_consumers(self):
        lines = self.fixture("metax")
        direct, public = map(json.loads, lines[2:4])
        direct.update(device_index=0, synchronized_call_us=[1] * 7)
        public.update(device_index=0, synchronized_functional_us=[2] * 7)
        previous = [dict(r, library=LIBRARY) for r in (direct, public)]
        path = self.root / "run.log"
        for value in (True, *INVALID):
            log = stream(lines, value)
            path.write_text("\n".join(log))
            times = [log[1], json.dumps(direct), json.dumps(public)]
            checks = {
                "defaults": lambda: propose(previous, log, "metax", LIBRARY),
                "timings": lambda: list(paired(times)),
                "coverage": lambda: observations("metax", [path]),
                "mutation": lambda: mutation_profile(self.pack, log, LIBRARY),
            }
            for name, check in checks.items():
                with self.subTest(value=value, consumer=name):
                    if value is True:
                        self.assertTrue(check())
                    else:
                        with self.assertRaises(ValueError):
                            check()

    def test_cpu_can_use_default_stream(self):
        for value in (False, MISSING):
            lines = stream(self.fixture("cpu"), value)
            self.assertEqual(list(joint_log(lines, "cpu", LIBRARY)), lines)
            self.assertIn("demo", evaluate(self.pack, lines, "cpu", LIBRARY, "test")["qualified"])

    def test_protocol_rows_separate_warnings_during_projection(self):
        lines = self.fixture("metax")
        extra = json.dumps(dict(json.loads(lines[2]), provider="unrelated"))
        summary = json.loads(lines[-1])
        summary["executed_invocations"] += 1
        lines[-1:] = [extra, json.dumps(summary)]
        for i in range(len(lines)):
            with self.subTest(boundary=i):
                split = lines[:i] + ["Warning aten::demo falling back", lines[i], " to CPU"] + lines[i+1:]
                self.assertIn("demo", evaluate(self.pack, split, "metax", LIBRARY, "test")["qualified"])

    def test_state_selection(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires the reference PyTorch SDK")
        from aten_state_pack import generate as state
        from aten_state_pack.select_profiles import narrow

        source, log, dest = (self.root / name for name in ("source", "state.log", "selected"))
        schema = state.catalogue()["adam_update"]["schema"]
        state.generate(source, dict(device="nvidia", torch="2.8", registrations={schema: ["CUDA"]}))
        lines = runner_log(source, LIBRARY)
        for value in ("false", 1):
            log.write_text("\n".join(stream(lines, value)))
            with self.assertRaisesRegex(ValueError, "explicit device stream"):
                narrow(source, log, dest, sha256=LIBRARY)
            self.assertFalse(dest.exists())
        log.write_text("\n".join(lines))
        self.assertIn("adam_update", narrow(source, log, dest, sha256=LIBRARY)["allowed_profiles"])


if __name__ == "__main__":
    unittest.main()
