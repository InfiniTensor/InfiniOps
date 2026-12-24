"""Real generated Add contract, local Registry/Plan and provider layout regression."""
import importlib.util
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class OutputLayoutTest(unittest.TestCase):
    def test_real_cpu_add_and_independent_layout_oracle(self):
        compiler = shutil.which("g++") or shutil.which("clang++")
        rt = ROOT / ".build/rt-source/src"
        prefix = ROOT / ".build/rt-prefix/include"
        if not compiler or not rt.is_dir() or not prefix.is_dir():
            self.skipTest("C++17 compiler and local InfiniRT source/headers required")
        spec = importlib.util.spec_from_file_location("layout_codegen", ROOT / "tools/generate_contracts.py")
        generator = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(generator)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            generator.generate(ROOT / "contracts/arithmetic/add.json", root / "infini/ops/contracts")
            executable = root / "layout-test.exe"
            command = [compiler, "-std=c++17", "-pedantic-errors", "-pthread",
                       "-DINFINIOPS_BUILDING_LIBRARY=1"]
            command += ["-I" + str(p) for p in (root, ROOT / "include", prefix, rt)]
            assembly = root / "assembly.cc"
            assembly.write_text("""#include <infini/ops/provider_sdk.h>
namespace infini::ops::sdk {
void register_cpu_add(Registry &);
const Registry &global_registry() {
  static Registry registry;
  static const bool ready = (register_cpu_add(registry), registry.freeze(), true);
  return registry;
}
}
""")
            command += ["-DINFINIOPS_PACKAGE_ANCHOR=register_cpu_add", str(assembly),
                        str(ROOT / "providers/cpu/native/add_v2/add_v2.cc"),
                        str(ROOT / "tests/test_output_layout.cc"), str(ROOT / "src/runtime.cc"),
                        str(rt / "tensor_view.cc"), "-o", str(executable)]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            result = subprocess.run([str(executable)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("OUTPUT_LAYOUT_AND_REAL_ADD_PASSED trials=1200", result.stdout)


if __name__ == "__main__":
    unittest.main()
