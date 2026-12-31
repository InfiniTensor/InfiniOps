"""Regression checks for qualification warnings, independent of a device SDK."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from aten_pack.diagnostics import diagnostic, warnings


def scan(*lines):
    return list(warnings(diagnostic(line) for line in lines))


class Diagnostics(unittest.TestCase):
    def test_wrapped_fallback(self):
        for lines in [
            ("Warning aten::dot falling back", " to execute this operation on", " CPU"),
            ("Warning aten::dot falling", "back to execute this operation on", "CPU"),
            ("Warning aten::dot", "fell back to CPU"),
            ("Warning aten::dot.Tensor executed on CPU as a fallback",),
            ("Warning aten::dot will fall back to run on the CPU.",),
            ("Warning falling back", " to CPU for aten::dot",),
        ]:
            with self.subTest(lines=lines):
                self.assertEqual(scan(*lines), [("CPU fallback", ["aten::dot"])])

    def test_structured_codes(self):
        for kind in ("warning", "diagnostic"):
            for key in ("code", "reason_code"):
                for code in ("fallback_to_cpu", " CPU-Fallback ", "FALL-BACK-TO-CPU", "fallback_cpu"):
                    with self.subTest(kind=kind, key=key, code=code):
                        line = json.dumps(dict(record=kind, symbol="aten::dot", **{key: code}))
                        self.assertEqual(scan(line), [("CPU fallback", ["aten::dot"])])
        self.assertEqual(scan('{"record":"warning","message":"fell back to CPU"}'),
                         [("CPU fallback", [])])
        for key in ("code", "reason_code", "symbol", "message", "reason"):
            with self.assertRaisesRegex(ValueError, "invalid diagnostic"):
                scan(json.dumps({"record": "diagnostic", key: ["fallback_to_cpu"]}))

    def test_distinct_events(self):
        for head in ("Warning: ", " [W1227 12:00:00] ", "a.py:20: UserWarning: ",
                     "[rank1]: ", "[pid=10] ", "INFO ", "aten::other ", "  aten::other "):
            with self.subTest(head=head):
                self.assertEqual(scan("Warning aten::dot falling back to GPU", head + "CPU utilization"), [])
                self.assertEqual(scan("Warning aten::dot checking CPU", head + "falling back to GPU"), [])
        self.assertEqual(scan("Warning aten::dot", "Warning: fell back to CPU"),
                         [("CPU fallback", [])])
        self.assertEqual(scan("aten::dot falls back to CPU", "Warning aten::mm fell back to CPU"),
                         [("CPU fallback", ["aten::dot"]), ("CPU fallback", ["aten::mm"])])

    def test_protocol_and_process_boundaries(self):
        for boundary in ("", "  ", "INFINIOPS_VERIFIED {}", "CANONICAL torch",
                         '{"record":"run_summary"}', '{"case":"aten::dot/cpu_fallback"}',
                         '{"record":"diagnostic","message":"CPU usage"}'):
            with self.subTest(boundary=boundary):
                self.assertEqual(scan("Warning aten::dot falling back", boundary, " to CPU"), [])
        self.assertEqual(scan('{"record":"warning","code":"fallback","message":"CPU load"}'), [])
        self.assertEqual(scan('{"record":"warning","message":"falling back"}', " to CPU"), [])

    def test_legitimate_names(self):
        name = "aten::_grid_sampler_2d_cpu_fallback"
        self.assertEqual(scan("Compiled " + name, "Warning: registered " + name + ".out",
                              json.dumps(dict(record="diagnostic", symbol=name, message="registered")),
                              "registered aten::fallback_to_cpu", "cpu_fallback_disabled"), [])

    def test_bounded_continuation(self):
        self.assertEqual(scan("Warning aten::dot", *([" part"] * 6), " fell back to CPU"),
                         [("CPU fallback", [])])
        self.assertEqual(scan("Warning aten::dot", " " + "x" * 1024, " fell back to CPU"),
                         [("CPU fallback", [])])
        self.assertEqual(scan("Warning aten::dot falling back", " " + "x" * 1024, " to CPU"), [])
        self.assertEqual(scan("x" * 1024 + " aten::dot fell back to CPU"),
                         [("CPU fallback", ["aten::dot"])])

    def test_other_diagnostics(self):
        self.assertEqual(scan("Warning aten::dot an autograd", "kernel was not registered"),
                         [("missing autograd kernel", ["aten::dot"])])
        self.assertEqual(scan("Warning aten::dot casting input", "of dtype float64 to float32"),
                         [("backend dtype narrowing", ["aten::dot"])])


if __name__ == "__main__":
    unittest.main()
