import tempfile
import ast
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

from compare import PHASES, STAGES, compare, read_log
import run as runner


def valid_log():
    lines = [
        "GRAPH nodes=3 edges=2 gemm_kernels=1 rms_kernels=1 add_kernels=1 dependency_paths=verified",
        "LIBRARY /sdk/lib/libinfiniops.so",
        "LIBRARY /sdk/lib/libinfinirt.so",
    ]
    for i, phase in enumerate(sorted(PHASES)):
        for stage in sorted(STAGES):
            lines.append(
                f"DATA {phase} {stage} " + " ".join([f"{0x3F800000 + i:08x}"] * 48)
            )
    lines.append(
        "PASS mixed_graph mode=legacy capture=relaxed invocation=saved-fields "
        "replays=3 observations=15 capture_no_execute=1 scalars_frozen=1 "
        "rebind_does_not_update_graph=1 no_retry=1 no_capture_allocator=1"
    )
    return "\n".join(lines) + "\n"


class CompareTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.left = Path(self.temp.name) / "left.log"
        self.right = Path(self.temp.name) / "right.log"
        self.left.write_text(valid_log())
        self.right.write_text(valid_log())

    def test_complete_equal(self):
        self.assertEqual(compare(self.left, self.right)["float_values"], 720)

    def test_one_bit_mismatch(self):
        self.right.write_text(valid_log().replace("3f800000", "3f800001", 1))
        with self.assertRaisesRegex(AssertionError, "bits differ"):
            compare(self.left, self.right)

    def test_missing_stage(self):
        self.right.write_text(
            "\n".join(
                x
                for x in valid_log().splitlines()
                if not x.startswith("DATA replay0 rms")
            )
        )
        with self.assertRaises(AssertionError):
            read_log(self.right)

    def test_no_dependency(self):
        self.right.write_text(valid_log().replace("edges=2", "edges=0"))
        with self.assertRaises(AssertionError):
            read_log(self.right)

    def test_pass_text_only(self):
        self.right.write_text(valid_log().splitlines()[-1])
        with self.assertRaises(AssertionError):
            read_log(self.right)

    def test_fail_then_pass(self):
        self.right.write_text("FAIL mixed_graph original failure\n" + valid_log())
        with self.assertRaisesRegex(AssertionError, "failure in log"):
            read_log(self.right)

    def test_duplicate_observation(self):
        log = valid_log()
        record = next(line for line in log.splitlines() if line.startswith("DATA "))
        self.right.write_text(log + record + "\n")
        with self.assertRaisesRegex(AssertionError, "duplicate observation"):
            read_log(self.right)

    def test_duplicate_success(self):
        log = valid_log()
        self.right.write_text(log + log.splitlines()[-1] + "\n")
        with self.assertRaisesRegex(AssertionError, "missing/duplicate PASS"):
            read_log(self.right)

    def test_duplicate_protocol_field(self):
        self.right.write_text(valid_log().replace("replays=3", "replays=9 replays=3"))
        with self.assertRaisesRegex(AssertionError, "duplicate protocol field"):
            read_log(self.right)

    def test_missing_protocol_field(self):
        self.right.write_text(valid_log().replace("capture_no_execute=1", ""))
        with self.assertRaisesRegex(AssertionError, "missing protocol check"):
            read_log(self.right)

    def test_malformed_word_count(self):
        self.right.write_text(valid_log().replace("3f800000 ", "", 1))
        with self.assertRaises(AssertionError):
            read_log(self.right)

    def test_malformed_hex(self):
        self.right.write_text(valid_log().replace("3f800000", "not-hex!", 1))
        with self.assertRaises(ValueError):
            read_log(self.right)

    def test_guards_are_not_python_assert_statements(self):
        for name in ("compare.py", "run.py"):
            tree = ast.parse((Path(__file__).parent / name).read_text())
            self.assertFalse(
                any(isinstance(node, ast.Assert) for node in ast.walk(tree)), name
            )

    def test_runner_rejects_candidate_sdk_hash_before_external_commands(self):
        work = Path(self.temp.name) / "runner-work"
        old = Path(self.temp.name) / "old"
        new = Path(self.temp.name) / "candidate"
        expected_old = (
            "28b6b61a66fa83688a79a613b33ddaf69b56e9acc9b7da2685d9666742e9ac1a"
        )

        def fake_digest(path):
            path = Path(path)
            if path == old / "lib/libinfiniops.so":
                return expected_old
            if path == new / "lib/libinfiniops.so":
                return "0" * 64
            return "source-observation"

        argv = [
            "run.py",
            "--legacy-sdk",
            str(old),
            "--candidate-sdk",
            str(new),
            "--candidate-sha256",
            "1" * 64,
            "--work",
            str(work),
        ]
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch.object(runner, "digest", fake_digest),
            mock.patch.object(runner.subprocess, "run") as execute,
        ):
            with self.assertRaisesRegex(
                AssertionError, "candidate installed DSO hash mismatch"
            ):
                runner.main()
        execute.assert_not_called()
        report = json.loads((work / "report.json").read_text())
        self.assertEqual(report["status"], "FAILED")
        self.assertEqual(report["commands"], [])
        self.assertEqual(report["python_optimize"], sys.flags.optimize)


if __name__ == "__main__":
    unittest.main()
