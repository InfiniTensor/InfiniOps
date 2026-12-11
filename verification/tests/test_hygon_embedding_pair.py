"""Host checks for the device Embedding pair receipts."""

import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hygon_embedding import run_pair as pair
from tools.verify_hygon_mixed_graph_pair import verify_infini_rt


class EmbeddingPairTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.bdf = "0000:f5:00.0"
        self.arms, self.stack = {}, {}
        shared = []
        for name in ("libinfinirt.so", "libcudart.so.12", "libcublas.so.12"):
            path = self.root / name
            path.write_bytes(name.encode())
            self.stack[name] = pair.sha256_file(path)
            shared.append(path)
        # Closed-form values written independently of the verifier's gather/renorm loop.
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
            ops = out / "libinfiniops.so"
            ops.write_bytes(role.encode())
            self.arms[role] = (None, None, ops, pair.sha256_file(ops))
            (out / "stdout").write_text(f"HYGON_EMBEDDING_EAGER_COMPLETE ordinal=7 pci={self.bdf}\n")
            (out / "exit").write_text("0\n")
            (out / "loader.42").write_text("".join(
                f"42: calling init: {lib.as_posix()}\n" for lib in [ops, *shared]))
            for name, values in self.values.items():
                self.payload(role, name, values)

    def payload(self, role, name, values):
        (self.root / role / "data" / name).write_bytes(struct.pack(f"<{len(values)}f", *values))

    def verify(self):
        return pair.check_results(self.root, 7, self.bdf, self.arms, self.stack, None, {})

    def test_correct_storage_and_libraries(self):
        libs, files = self.verify()
        self.assertEqual(files.keys(), self.values.keys())
        self.assertEqual(libs["new"]["loaded"]["libinfiniops.so"]["sha256"], self.arms["new"][3])

    def test_both_arms_ignoring_live_renorm_fail_reference(self):
        for role in self.arms:
            self.payload(role, "l1-table.bin", [-3, 4, -91, 5, -12, -92, -15, 8, -93])
        with self.assertRaisesRegex(ValueError, "l1-table"):
            self.verify()

    def test_both_arms_must_preserve_exact_stride_guard(self):
        for role in self.arms:
            self.payload(role, "scalar.bin", [8, -99.00001, 6, -99])
        with self.assertRaisesRegex(ValueError, "scalar"):
            self.verify()

    def test_tolerated_float_still_requires_same_arm_bytes(self):
        altered = list(self.values["l1-out.bin"])
        altered[0] += 0.0000002
        self.payload("new", "l1-out.bin", altered)
        with self.assertRaisesRegex(ValueError, "differs between arms"):
            self.verify()

    def test_wrong_mapped_sdk_rejected(self):
        path = self.root / "new" / "loader.42"
        path.write_text(path.read_text().replace(self.arms["new"][2].as_posix(), self.arms["old"][2].as_posix()))
        with self.assertRaisesRegex(ValueError, "loaded Ops differs"):
            self.verify()

    def test_missing_storage_is_rejected(self):
        self.payload("new", "padding.bin", [6, 8])
        with self.assertRaisesRegex(ValueError, "storage length"):
            self.verify()

    def test_wrong_physical_card_is_rejected(self):
        path = self.root / "new" / "stdout"
        path.write_text(path.read_text().replace("f5:", "f6:"))
        with self.assertRaisesRegex(ValueError, "wrong PCI device"):
            self.verify()

    def test_separate_runtime_and_sdk_precedence(self):
        sdk = self.root / "new"
        verify_infini_rt([sdk, self.root], self.stack["libinfinirt.so"])
        (sdk / "libinfinirt.so").write_bytes(b"incorrect runtime in SDK")
        with self.assertRaisesRegex(ValueError, "Wrong InfiniRT"):
            verify_infini_rt([sdk, self.root], self.stack["libinfinirt.so"])


if __name__ == "__main__":
    unittest.main()
