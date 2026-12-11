import json
from pathlib import Path
import tempfile
import unittest

from tools.compare_http_cancel_dispatch import compare


class CancelDispatchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def arm(self, name, *, second_page=3, second_output="peer two", canceled_id="canceled"):
        directory = self.root / name
        directory.mkdir()
        report = {
            "status": "COMPLETED", "dispatch_windows": {"cancel": [1, 5]},
            "plain": [{"usage": {"prompt_tokens": n}} for n in (17, 128, 257)],
            "peers": [{"text": "peer one"}, {"text": second_output}],
            "disconnect_request_id": canceled_id,
            "original_disconnect_log_lines": [f"Request {canceled_id} was cancelled"],
            "after_cancel": {"final": {"usable": 8, "total": 8, "pending_frees": 0, "active": []}},
        }
        (directory / "result.json").write_text(json.dumps(report), encoding="utf-8")
        (directory / "server.exit").write_text("0\n", encoding="utf-8")
        for name in ("server-identity.json", "closed.json"):
            (directory / name).write_text('{"native":{"ops":"wheel"}}', encoding="utf-8")
        events = [
            {"at_ns": 2, "prefill": True, "requests": [
                {"id": "first", "prompt": 17, "generated": 0, "pages": [1]},
                {"id": "canceled", "prompt": 128, "generated": 0, "pages": [2]},
            ]},
            {"at_ns": 3, "prefill": True, "requests": [
                {"id": "second", "prompt": 257, "generated": 0, "pages": [second_page]},
            ]},
        ]
        (directory / "dispatch.jsonl").write_text(
            "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
        )
        return directory

    def test_both_peers_require_matching_physical_dispatch(self):
        baseline = self.arm("old")
        candidate = self.arm("new", second_page=5)
        result = compare([baseline], [candidate])
        self.assertEqual(result["status"], "INSUFFICIENT_MATCHED_DISPATCH")
        self.assertEqual(result["matched_pairs"], 1)
        self.assertEqual(result["unmatched_prompt_tokens"], [257])

    def test_same_schedule_divergence_is_reported(self):
        baseline = self.arm("old")
        candidate = self.arm("new", second_output="different")
        result = compare([baseline], [candidate])
        self.assertEqual(result["status"], "MATCHED_DISPATCH_OUTPUT_DIFFER")
        self.assertEqual(result["matched_pairs"], 2)
        self.assertEqual([diff["prompt_tokens"] for diff in result["differences"]], [257])

    def test_cancelled_request_must_appear_in_trace(self):
        baseline = self.arm("old")
        candidate = self.arm("new", canceled_id="absent")
        with self.assertRaisesRegex(ValueError, "absent from the trace"):
            compare([baseline], [candidate])
