import importlib.util
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "adversarial", ROOT / "tests/devices/verify_adversarial.py"
)
adversarial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adversarial)


@unittest.skipUnless((ROOT / "examples/external_provider").is_dir(), "examples/external_provider omitted from source tree")
class FaultFixtureTests(unittest.TestCase):
    def test_faults_are_in_nondefault_provider_and_preserve_good_source(self):
        path = ROOT / "examples/external_provider/add_reverse.cc"
        before = path.read_bytes()
        source = before.decode()
        for mode in ("control", "wrong_result", "nan", "input_mutation"):
            mutated = adversarial.faulty_provider(source, mode)
            self.assertIn('"verification.bad.add"', mutated)
            self.assertIn("INFINIOPS_IMPLEMENTATION(GROUP, verification_bad_add)", mutated)
        self.assertEqual(before, path.read_bytes())
        self.assertIn("quiet_NaN", adversarial.faulty_provider(source, "nan"))
        self.assertIn(
            "const_cast<float*>(a)[0]",
            adversarial.faulty_provider(source, "input_mutation"),
        )

    def test_unknown_mode_or_changed_fixture_is_not_silently_accepted(self):
        with self.assertRaises(ValueError):
            adversarial.faulty_provider("unrelated", "control")
        source = (ROOT / "examples/external_provider/add_reverse.cc").read_text()
        with self.assertRaises(ValueError):
            adversarial.faulty_provider(source, "invented")

    def test_unrelated_failure_or_unexecuted_nondefault_cannot_pass(self):
        record = {
            "returncode": 1,
            "stdout": "provider=external.cpu.add.reverse shared_cases=4\nBEGIN provider=verification.bad.add\n",
            "stderr": "independent Add golden mismatch",
        }
        adversarial.check_probe_result(record, "nan")
        for field, value in (
            ("returncode", 2),
            ("stderr", "missing library"),
            ("stdout", "provider=external.cpu.add.reverse shared_cases=4"),
        ):
            with self.subTest(field=field):
                with self.assertRaises(RuntimeError):
                    adversarial.check_probe_result({**record, field: value}, "nan")
