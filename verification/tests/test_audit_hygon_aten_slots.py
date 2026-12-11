import copy
import unittest

from tools import audit_hygon_aten_slots as tool


BASELINE, CANDIDATE, RT = "1" * 64, "2" * 64, "3" * 64


def observations(old, new):
    def arm(prefix, ops, slots):
        return {
            "sdk_libraries": {f"/{prefix}/lib/libinfiniops.so": ops,
                              "/fixed/lib/libinfinirt.so": RT},
            "observed": {f"hygon/{operator}": {"active": active, "default": default}
                         for operator, (active, default) in slots.items()},
        }

    return {"devices": ["hygon"], "gpu_executed": False,
            "status": "LEGACY_DISPATCH_QUERIES_MATCH" if old == new else "LEGACY_DISPATCH_QUERIES_DIFFER",
            "artifacts": {"baseline": arm("old", BASELINE, old),
                          "candidate": arm("new", CANDIDATE, new)}}


class HygonAtenSlotsTest(unittest.TestCase):
    def test_preserves_present_and_unavailable_alternates_without_runtime_claim(self):
        rows = {"add": ([0, 1], 0), "gemm": ([0], 0), "rotary_embedding": ([0, 1], 1)}
        result = tool.audit(observations(rows, rows), BASELINE, CANDIDATE, RT)
        self.assertEqual(result["status"], "HYGON_ATEN_AVAILABILITY_MATCH")
        self.assertEqual(result["routes"]["add"]["status"], "ALTERNATE_PRESERVED")
        self.assertEqual(result["routes"]["gemm"]["status"], "ALTERNATE_STILL_UNAVAILABLE")
        self.assertEqual(result["routes"]["rotary_embedding"]["baseline"]["default"], 1)
        self.assertFalse(result["aten_runtime_qualified"])

    def test_missing_alternate_expansion_and_changed_default_all_differ(self):
        old = {"add": ([0, 1], 0), "gemm": ([0], 0), "rotary_embedding": ([0, 1], 0)}
        new = {"add": ([0], 0), "gemm": ([0, 2], 0), "rotary_embedding": ([0, 1], 1)}
        result = tool.audit(observations(old, new), BASELINE, CANDIDATE, RT)
        self.assertEqual(result["status"], "HYGON_ATEN_AVAILABILITY_DIFFERS")
        self.assertEqual({name: row["status"] for name, row in result["routes"].items()}, {
            "add": "MISSING_LEGACY_ALTERNATE",
            "gemm": "UNEXPECTED_ALTERNATE",
            "rotary_embedding": "DEFAULT_SLOT_CHANGED",
        })

    def test_explicit_slot_order_is_part_of_the_observation(self):
        old = {"add": ([0, 1], 0), "gemm": ([0, 2], 0), "rotary_embedding": ([0, 1], 0)}
        new = dict(old, gemm=([2, 0], 0))
        result = tool.audit(observations(old, new), BASELINE, CANDIDATE, RT)
        self.assertEqual(result["status"], "HYGON_ATEN_AVAILABILITY_DIFFERS")
        self.assertEqual(result["routes"]["gemm"]["status"], "ACTIVE_SLOT_ORDER_CHANGED")

    def test_rejects_wrong_loaded_libraries_and_malformed_metadata(self):
        rows = {"add": ([0], 0), "gemm": ([0], 0), "rotary_embedding": ([0], 0)}
        report = observations(rows, rows)
        with self.assertRaisesRegex(ValueError, "intended Ops and shared fixed RT"):
            tool.audit(report, CANDIDATE, BASELINE, RT)
        with self.assertRaisesRegex(ValueError, "intended Ops and shared fixed RT"):
            tool.audit(report, BASELINE, CANDIDATE, "4" * 64)
        report["devices"] = ["metax"]
        with self.assertRaisesRegex(ValueError, "Hygon metadata"):
            tool.audit(report, BASELINE, CANDIDATE, RT)
        report["devices"] = ["hygon"]
        for active, default in (([0, 4], 0), ([0, 0], 0), ([False], 0), ([0], 1), ([1], 1)):
            with self.subTest(active=active, default=default):
                malformed = copy.deepcopy(report)
                malformed["artifacts"]["baseline"]["observed"]["hygon/add"] = {
                    "active": active, "default": default}
                with self.assertRaisesRegex(ValueError, "invalid Hygon slot"):
                    tool.audit(malformed, BASELINE, CANDIDATE, RT)
