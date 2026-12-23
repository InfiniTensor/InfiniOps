"""Host checks for the device Embedding pair receipts."""

import struct
import tempfile
import unittest
from pathlib import Path

from hygon_embedding import compare as pair


class EmbeddingPairTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        u, v = 3 / (17 + 1e-7), 3 / (7 + 1e-7)
        self.values = {
            "scalar.bin": (8, -99, 6, -99),
            "padding.bin": (8, 6, -99, 3, 4, -99, 8, 6, -99),
            "l2-table.bin": (3, 4, -91, 5, 12, -92, 4, 3, -93),
            "l2-out.bin": (4, 3, -99, 3, 4, -99, 4, 3, -99),
            "l1-table.bin": (-3*v, 4*v, -91, 5*u, -12*u, -92, -15, 8, -93),
            "l1-out.bin": (5*u, -12*u, -99, 5*u, -12*u, -99, -3*v, 4*v, -99),
        }
        for role in ("old", "new"):
            out = self.root / role
            (out / "data").mkdir(parents=True)
            for name, values in self.values.items():
                self.payload(role, name, values)

    def payload(self, role, name, values):
        (self.root / role / "data" / name).write_bytes(struct.pack(f"<{len(values)}f", *values))

    def verify(self):
        pair.compare(self.root / "old/data", self.root / "new/data")

    def test_correct_storage(self):
        self.verify()

    def test_both_arms_ignoring_live_renorm_fail_reference(self):
        for role in ("old", "new"):
            self.payload(role, "l1-table.bin", [-3, 4, -91, 5, -12, -92, -15, 8, -93])
        with self.assertRaisesRegex(ValueError, "l1-table"):
            self.verify()

    def test_both_arms_must_preserve_exact_stride_guard(self):
        for role in ("old", "new"):
            self.payload(role, "scalar.bin", [8, -99.00001, 6, -99])
        with self.assertRaisesRegex(ValueError, "scalar"):
            self.verify()

    def test_tolerated_float_still_requires_same_arm_bytes(self):
        altered = list(self.values["l1-out.bin"])
        altered[0] += 0.0000002
        self.payload("new", "l1-out.bin", altered)
        with self.assertRaisesRegex(ValueError, "differs between arms"):
            self.verify()
