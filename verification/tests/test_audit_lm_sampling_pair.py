import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.audit_lm_sampling_pair import compare_runs, validate_run


class SamplingAuditTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.log = Path(root.name) / "run.log"
        self.logits = Path(root.name) / "logits.bin"
        self.expect = {"libraries": {"libinfiniops.so": "frozen"},
                       "fixture": "locked", "decode_steps": 1, "cache_length": 128,
                       "device": {"visible_index": 0}}

    def write_run(self, *, sampled=True, token=510, second_random=0.375):
        one = struct.pack("<512e", *range(512))
        self.logits.write_bytes(one * 2)
        steps = []
        for index, phase in enumerate(("prefill", "decode")):
            step = {"phase": phase, "token": token if sampled else 511,
                    "logits_sha256": hashlib.sha256(one).hexdigest(),
                    "execution_report": {"mode": "eager", "fallback_reason": "",
                                         "device_graph_segments": 0, "host_segments": 0,
                                         "operator_count": 0}}
            if sampled:
                step.update(greedy_token=511, sampling={"top_k": 8, "top_p": 0.9,
                            "temperature": 0.75, "random_values": [second_random if index else 0.125]})
            steps.append(step)
        records = [{"status": "STEP", **step} for step in steps]
        records.append({"status": "COMPLETED", "cases": steps,
                        "libraries": self.expect["libraries"], "locked_fixture": self.expect["fixture"],
                        "cache_length": self.expect["cache_length"], "device_admission": self.expect["device"],
                        "logits_output": {"format": "<e", "shape": [2, 512],
                                          "sha256": hashlib.sha256(one * 2).hexdigest()}})
        self.log.write_text("\n".join(map(json.dumps, records)), encoding="utf-8")

    def test_matches_fresh_seeded_runs_and_greedy_control(self):
        self.write_run(sampled=False)
        greedy = validate_run(self.log, self.logits, sampled=False, **self.expect)
        self.write_run()
        sample = validate_run(self.log, self.logits, sampled=True, **self.expect)
        runs = {role: {"greedy": greedy, "sample": sample, "repeat": sample}
                for role in ("baseline", "candidate")}
        self.assertEqual(compare_runs(runs)["non_greedy_steps_per_sampling_run"], 2)
        self.write_run(token=509)
        runs["candidate"]["repeat"] = validate_run(self.log, self.logits, sampled=True, **self.expect)
        with self.assertRaisesRegex(ValueError, "Seeded sampling or full logits diverged"):
            compare_runs(runs)

    def test_rejects_changed_random_inputs_and_greedy_fallback(self):
        self.write_run(second_random=0.875)
        with self.assertRaisesRegex(ValueError, "explicit randomness"):
            validate_run(self.log, self.logits, sampled=True, **self.expect)
        self.write_run(token=511)
        with self.assertRaisesRegex(ValueError, "never diverged from greedy"):
            validate_run(self.log, self.logits, sampled=True, **self.expect)

    def test_checks_complete_logits_and_actual_top_k(self):
        self.write_run(token=500)
        with self.assertRaisesRegex(ValueError, "outside the observed top-k"):
            validate_run(self.log, self.logits, sampled=True, **self.expect)
        self.logits.write_bytes(b"short")
        with self.assertRaisesRegex(ValueError, "float16 logits"):
            validate_run(self.log, self.logits, sampled=True, **self.expect)
