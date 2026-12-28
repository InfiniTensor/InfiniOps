"""Check index guards and exact-signature ATen composition eligibility."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))


SOURCE = r"""
#include <ATen/ATen.h>
#include "indices.h"
using namespace infini::ops::aten_ops::indices;

template<typename F>
void must_reject(F check) {
  try {
    check();
  } catch (const c10::Error &) {
    return;
  }
  throw std::logic_error("invalid indices were accepted");
}

int main() {
  auto v = [](std::initializer_list<int64_t> x) { return at::tensor(x, at::kLong); };
  auto x = v({1, 2, 3, 4}).view({2, 2});
  along_axis(x, -1, v({1, 1, 0}).view({1, 3}));
  must_reject([&] { along_axis(x, -3, x); });
  must_reject([&] { along_axis(x, 2, x); });
  must_reject([&] { along_axis(x, 1, v({0})); });
  must_reject([&] { along_axis(x, 1, v({0, 0, 0}).view({3, 1})); });
  must_reject([&] { along_axis(x, 1, v({-1}).view({1, 1})); });
  must_reject([&] { along_axis(x, 0, v({2}).view({1, 1})); });
  must_reject([&] { along_axis(x, 0, x.to(at::kFloat)); });
  sorted_in_range(v({0, 0, 2}), 3);
  segments(v({0, 2, 2, 3}), v({0, 2, 1}));
  must_reject([&] { sorted_in_range(v({-1, 1}), 2); });
  must_reject([&] { sorted_in_range(v({1, 0}), 2); });
  must_reject([&] { sorted_in_range(v({0, 2}), 2); });
  must_reject([&] { sorted_in_range(v({1}), 0); });
  must_reject([&] { sorted_in_range(v({0, 1}).view({1, 2}), 2); });
  must_reject([&] { sorted_in_range(v({0, 1}).to(at::kFloat), 2); });
  must_reject([&] { segments(v({0, 1}), v({0, 1})); });
  must_reject([&] { segments(v({1, 2}), v({0, 1})); });
  must_reject([&] { segments(v({0, 3}), v({0, 1})); });
  must_reject([&] { segments(v({0, 2}), v({0, -1})); });
  must_reject([&] { segments(v({0, 2}), v({0, 2147483648LL})); });
}
"""


@unittest.skipUnless(importlib.util.find_spec("torch") and shutil.which("c++")
                     and sys.platform in ("darwin", "linux"), "needs a local CPU Torch SDK and C++")
class IndexGuardTests(unittest.TestCase):
    def test_bounds_order_endpoints(self):
        import torch

        sdk = Path(torch.__file__).resolve().parent
        headers = Path(__file__).resolve().parents[1] / "tools/aten_additional"
        with tempfile.TemporaryDirectory() as directory:
            executable = Path(directory) / "check"
            cmd = ["c++", "-std=c++17", "-I" + str(headers), "-I" + str(sdk / "include"),
                   "-D_GLIBCXX_USE_CXX11_ABI=" + str(int(torch._C._GLIBCXX_USE_CXX11_ABI)),
                   "-x", "c++", "-", "-L" + str(sdk / "lib"), "-ltorch_cpu", "-lc10",
                   "-Wl,-rpath," + str(sdk / "lib"), "-o", str(executable)]
            subprocess.run(cmd, input=SOURCE, text=True, check=True)
            subprocess.run([str(executable)], check=True)


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional CPU Torch SDK")
class CompositionTests(unittest.TestCase):
    def test_primary_mapping_is_checked_before_registration(self):
        from aten_additional import generate, remaining
        schema = remaining.catalogue()["add_relu"]["schema"]
        dispatch = dict(device="cpu", torch="test", registrations={schema: ["CPU"]})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            generate.generate(root/"same", dispatch, section="recipes", existing={"add_relu": schema})
            summary = json.loads((root/"same/manifest.json").read_text())
            self.assertNotIn("add_relu", summary["generated"])
            self.assertIn("already supplied", summary["unavailable"]["add_relu"])
            with self.assertRaisesRegex(ValueError, "conflicting contract"):
                generate.generate(root/"changed", dispatch, section="recipes",
                                  existing={"add_relu": "different"})
            with self.assertRaisesRegex(ValueError, "duplicates primary schema"):
                generate.generate(root/"alias", dispatch, section="recipes", existing={"other": schema})

    def test_gather_shape_order_and_repeated_indices(self):
        from aten_additional import remaining
        row = remaining.catalogue()["gather"]
        spec, suite, _, body, _ = remaining.lower("gather", row)
        self.assertLess(body.index("indices::along_axis"), body.index("op.callBoxed"))
        self.assertIn("int64", spec["dtypes"])
        cases = [c for c in suite["cases"] if not c.get("expect_reject")]
        self.assertEqual(cases[0]["out0"]["expected"], [2., 1., 2., 0.])
        for c in cases:
            self.assertEqual(c["out0"]["shape"], c["input_index"]["shape"])
        for c in cases[1:]:
            self.assertEqual(c["out0"]["expected"], [6., 4., 6., 8.])

    def test_dispatch_holes_preserve_the_contract(self):
        import torch
        from aten_additional import composition, generate

        registrations = {}
        targets = set()
        for target, operands in composition.RECIPES.values():
            targets.add(composition.schema(target))
            for op in operands:
                registrations[composition.schema(op)] = ["CPU"]
        dispatch = dict(device="cpu", torch=str(torch.__version__))
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            direct = {**registrations, **{name: ["CPU"] for name in targets}}
            generate.generate(p / "original", dict(dispatch, registrations=direct), section="recipes")
            generate.generate(p / "composed", dict(dispatch, registrations=registrations), section="recipes")
            baseline = json.loads((p / "original/manifest.json").read_text())
            composed = json.loads((p / "composed/manifest.json").read_text())
            self.assertNotIn("decompositions", baseline)
            self.assertEqual(composed["generated"], baseline["generated"])
            self.assertEqual(set(composed["decompositions"]), set(composition.RECIPES))
            for name in composition.RECIPES:
                for bucket in ("contracts", "suites"):
                    f = Path(bucket) / "functional" / (name + ".json")
                    self.assertEqual((p / "original" / f).read_bytes(), (p / "composed" / f).read_bytes())

            del registrations[composition.schema("bucketize.Tensor")]
            generate.generate(p / "partial", dict(dispatch, registrations=registrations), section="recipes")
            partial = json.loads((p / "partial/manifest.json").read_text())
            self.assertEqual(set(partial["generated"]), {"add_relu"})
            self.assertEqual(set(partial["unavailable"]), {"histogram", "histogram_edges"})

    def test_unrelated_schema_cannot_acquire_a_recipe(self):
        from aten_additional import composition
        for op in composition.RECIPES:
            self.assertFalse(composition.resolve(op, "aten::unknown()", lambda s: True))
            self.assertFalse(composition.resolve(op, None, lambda s: True))


if __name__ == "__main__":
    unittest.main()
