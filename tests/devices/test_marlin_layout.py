"""Check device layout helpers against the independent checkpoint generator."""

import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]


class MarlinLayout(unittest.TestCase):
    def test_inverse_permutations(self):
        layout = ROOT / "providers/common/marlin/layout.h"
        oracle = ROOT / "suites/generators/w4_marlin.py"
        if not layout.exists() or not oracle.exists():
            self.skipTest("Marlin sources not selected")
        ref = runpy.run_path(str(oracle))
        # Exercise offsets across both tile dimensions, including the second
        # 64-column bank that is absent from a single-tile device fixture.
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "layout.cc"
            binary = Path(tmp) / "layout"
            source.write_text(r"""
#include "providers/common/marlin/layout.h"
#include <iostream>
using namespace infini::ops::marlin;
int main() {
  for (unsigned n = 0; n < 128; ++n)
    std::cout << scale(n, true) << ' ' << scale(n, false) << ' '
              << awq(n) << ' ' << zero(n) << '\n';
  for (unsigned k = 0; k < 32; ++k)
    for (unsigned n = 0; n < 128; ++n)
      std::cout << weight(k, n, 128) << '\n';
}
""")
            cxx = os.environ.get("INFINIOPS_TEST_CXX", os.environ.get("CXX", "c++"))
            subprocess.run([cxx, "-std=c++17", "-I", str(ROOT), str(source), "-o", str(binary)],
                           check=True)
            rows = subprocess.check_output([binary], text=True).splitlines()
        single, grouped, awq, zero = zip(*(map(int, row.split()) for row in rows[:128]))
        original = list(range(128))
        for single_group, inverse in [(True, single), (False, grouped)]:
            packed = ref["permute"](original, ref["scale_order"](single_group))
            self.assertEqual([packed[i] for i in inverse], original)
        self.assertEqual(list(awq), ref["permute"](original, ref["AWQ"]))
        zeros = ref["permute"](packed, ref["INTERLEAVE"])
        self.assertEqual([zeros[i] for i in zero], original)
        tiled = [(tk * 16 + ik) * 128 + tn * 16 + j
                 for tk in range(2) for tn in range(8) for ik in range(16) for j in range(16)]
        weights = ref["permute"](tiled, ref["weight_order"]())
        self.assertEqual([weights[int(i)] for i in rows[128:]], list(range(4096)))


if __name__ == "__main__":
    unittest.main()
