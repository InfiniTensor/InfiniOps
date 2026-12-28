"""Offline contract, layout and oracle checks for packed routed linear."""
import hashlib
import json
import re
from itertools import product
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from aten_marlin_pack import cases, generate
from aten_pack.qualify import certify
from aten_routing import generate as routing
from generate_contracts import load_catalog
from generate_suites import check_tensor
from runner_codegen import canonical_case_hash


class PackedLayout(unittest.TestCase):
    def test_multitile_vectors(self):
        # Digests obtained independently using the _marlin_pack test oracle
        # from b4ad71b9, tests/test_gptq_marlin_repack.py, on a 64 x 128 input.
        vectors = {
            (4, False): "7c83254b7edc98026c42069daf5e491de545fc1c4ef5a4a50f00ab5f753fc42d",
            (4, True): "ce581bdfab0d8d7df16098d4e7665ef161fdfb57714de079169bf00d017d99e6",
            (8, False): "1c72b02c080f7227e83000b917661ccb9e6b9b95e3c97a0f8d89bd52d6b2725e",
            (8, True): "48538f540a2027e6fe3c9db67cd91104b8c724f9fc794339e19074d9527868f8",
        }
        for (bits, i8), digest in vectors.items():
            flat = [(i*37 + i//7 + i*i//11) % (1 << bits) for i in range(64*128)]
            matrix = [flat[i:i+128] for i in range(0,len(flat),128)]
            words = cases.packed_weight(matrix, bits, i8)
            packed = struct.pack(f"<{len(words)}i", *words)
            self.assertEqual(hashlib.sha256(packed).hexdigest(), digest)

    def test_rank_bounded_tile_grid(self):
        # Audit the implementation's axis maps against the packing oracle. Use
        # multiple tiles in both directions and distinguish two matrix batches.
        source = (generate.HERE / "linear.cc").read_text()
        maps = re.findall(r"\.permute\(\{([0-9, ]+)\}\)", source)
        self.assertTrue(maps)
        for order in maps:
            self.assertLessEqual(len(order.split(",")), 7)
        for bits, i8, index in [(4, False, 0), (8, True, 1), (4, True, 2), (8, False, 2)]:
            axes = [int(v) for v in maps[index].split(",")]
            self.assertEqual(sorted(axes), list(range(7)))
            h, w = (32, 32) if i8 else (16, 64)
            k, n = 2*h, 3*w
            dims = [8, 4, w//16, 2, 2 if (bits == 8 and i8) else h//8,
                    4 if (bits == 8 and i8) else 2]
            addresses = []
            for coordinate in product(*(range(dims[i-1]) for i in axes[1:])):
                src = [0]*6
                for axis, x in zip(axes[1:], coordinate):
                    src[axis-1] = x
                offset = 0
                for dim, value in zip(dims, src):
                    offset = offset*dim + value
                addresses.append(offset)
            packed, matrices = [], []
            for batch in (0,1):
                q = [[(batch + 3*r + 5*c + r*c//9) % (1<<bits) for c in range(n)] for r in range(k)]
                matrices.append(q)
                words = cases.packed_weight(q, bits, i8)
                packed.extend((word >> shift) & ((1<<bits)-1) for word in words for shift in range(0,32,bits))
            for b, r, c in product(range(2), range(k), range(n)):
                tile = (b*(k//h) + r//h)*(n//w) + c//w
                offset = addresses[(r%h)*w + c%w]
                self.assertEqual(packed[tile*1024 + offset], matrices[b][r][c])

    def test_column_order(self):
        values = list(range(128))
        for grouped in (False, True):
            q = cases.columns(values, grouped)
            self.assertEqual(sorted(q), values)
            self.assertEqual(cases.columns(q, grouped), values)
        self.assertEqual(cases.columns(values, False)[:8], [0,1,8,9,16,17,24,25])
        self.assertEqual(cases.columns(values, True)[:8], list(range(0,64,8)))

    def test_shared_catalog_and_fixtures(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            root = p / "packed"
            target = {"device": "cpu", "torch": "example"}
            generate.generate(root, target)
            routing.generate(p / "standard", target)
            specs = load_catalog(p.glob("*/contracts/functional/*.json"))
            siblings = [s for s in specs if s["id"] == "infini.routed_quantized_linear"]
            self.assertEqual({s["overload"] for s in siblings}, {"Tensor.out", "Marlin.out"})
            self.assertEqual(len({s["functional_name"] for s in siblings}), 2)
            spec = next(s for s in siblings if s["overload"] == "Marlin.out")
            data = json.loads((root/"suites/functional"/(generate.NAME+".json")).read_text())
            fingerprints = set()
            for case in data["cases"]:
                fingerprints.add(canonical_case_hash(data["contract"], case))
                for t in spec["tensors"]:
                    entry = case[t["name"]]
                    if entry is None:
                        self.assertTrue(t["optional"])
                    else:
                        check_tensor(entry, t["access"] == "write", spec["dtypes"])
                if case.get("expect_reject"):
                    self.assertEqual(case["out"]["values"], case["out"]["expected"])
            self.assertEqual(len(fingerprints), len(data["cases"]))
            with self.assertRaises(ValueError):
                certify(root, {})
            with self.assertRaises(ValueError):
                generate.generate(p / "invalid", dict(target, torch=""))


if __name__ == "__main__":
    unittest.main()
