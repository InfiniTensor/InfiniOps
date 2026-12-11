"""Host checks for the public GEMM pair precision receipts."""

import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hygon_gemm import run_pair as pair


def storage(first, second):
    values = [-99] * 9232
    for batch, value in enumerate((first, second)):
        for row in range(64):
            offset = batch * 4616 + row * 72
            values[offset:offset + 64] = [value] * 64
    return struct.pack("<9232f", *values)


class GemmPairTest(unittest.TestCase):
    def setUp(self):
        self.old = {
            "legacy-call.bin": storage(64, -128),
            "legacy-prepared.bin": storage(128, -256),
            "legacy-rebound.bin": storage(32, -64),
        }
        self.candidate = {
            **self.old,
            "modern-default.bin": self.old["legacy-call.bin"],
            "modern-full.bin": storage(64.015625, -128.03125),
        }

    def test_legacy_parity_and_typed_precision(self):
        pair.compare_payloads(self.old, self.candidate)

    def test_typed_full_precision_cannot_lose_legacy_low_bits(self):
        self.candidate["modern-full.bin"] = self.old["legacy-call.bin"]
        with self.assertRaisesRegex(ValueError, "typed FullFp32"):
            pair.compare_payloads(self.old, self.candidate)

    def test_typed_default_cannot_change_legacy_recipe(self):
        self.candidate["modern-default.bin"] = self.candidate["modern-full.bin"]
        with self.assertRaisesRegex(ValueError, "typed default"):
            pair.compare_payloads(self.old, self.candidate)

    def test_matching_garbage_does_not_pass(self):
        data = bytearray(self.old["legacy-prepared.bin"])
        struct.pack_into("<f", data, 64 * 4, 0)
        self.old["legacy-prepared.bin"] = self.candidate["legacy-prepared.bin"] = bytes(data)
        with self.assertRaisesRegex(ValueError, "guard storage"):
            pair.compare_payloads(self.old, self.candidate)
