import importlib.util
import json
from pathlib import Path
import tempfile
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    sys.path.insert(0, str(ROOT / "tools"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ContractTests(unittest.TestCase):
    def test_zero_attribute_contract(self):
        compiler = module("generate_contracts")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            compiler.generate(ROOT / "tests/fixtures/new_operator/mul.json", output)
            text = (output / "mul.h").read_text()
            self.assertIn("example.mul@1:Tensor.Tensor.out", text)
            self.assertNotIn("double alpha", text)
            self.assertIn("functional", text)

    def test_duplicate_fields_unknown_fields_types_and_keywords(self):
        compiler = module("generate_contracts")
        original = json.loads((ROOT / "contracts/add.json").read_text())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            text = json.dumps(original)
            path.write_text(text[:-1] + ',"id":"infini.add"}')
            with self.assertRaises(ValueError):
                compiler.read_contract(path)
            for transform in (
                lambda s: s.update(unknown=True),
                lambda s: s.update(cpp_name="class"),
                lambda s: s.update(functional_name="and_eq"),
                lambda s: s["tensors"][0].update(name="char16_t"),
                lambda s: s["attributes"][0].update(name="const_cast"),
                lambda s: s["attributes"][0].update(type="Tensor"),
                lambda s: s["tensors"][0].update(extra=True),
            ):
                spec = json.loads(text)
                transform(spec)
                path.write_text(json.dumps(spec))
                with self.assertRaises(ValueError):
                    compiler.read_contract(path)

    def test_catalog_duplicate_and_stale_owned_outputs(self):
        compiler = module("generate_contracts")
        add = ROOT / "contracts/add.json"
        mul = ROOT / "tests/fixtures/new_operator/mul.json"
        with self.assertRaises(ValueError):
            compiler.load_catalog([add, add])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "generated"
            compiler.generate_catalog([add, mul], output, [], root / "catalog.cc")
            unrelated = output / "manual-sentinel.h"
            unrelated.write_text("not owned")
            self.assertTrue((output / "mul.h").exists())
            compiler.generate_catalog([add], output, [], root / "catalog.cc")
            self.assertFalse((output / "mul.h").exists())
            self.assertFalse((output / "mul.contract.json").exists())
            self.assertEqual(unrelated.read_text(), "not owned")
            self.assertNotIn("mul.h", (output / "all.h").read_text())

    def test_missing_suite_is_failure(self):
        suites = module("generate_suites")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                suites.generate(
                    [
                        ROOT / "contracts/add.json",
                        ROOT / "tests/fixtures/new_operator/mul.json",
                    ],
                    [ROOT / "tests/suites/add.json"],
                    Path(directory) / "test.cc",
                )
            self.assertFalse((Path(directory) / "test.cc").exists())

    def test_helper_translation_unit_needs_no_anchor(self):
        assembler = module("assemble_providers")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            provider = root / "provider.cc"
            helper = root / "helper.cc"
            provider.write_text("INFINIOPS_REGISTER_PROVIDER(example, factory)\n")
            helper.write_text("float helper(float x) {return x;}\n")
            assembler.assemble(
                [provider, helper], root / "assembly.cc", root / "count.txt"
            )
            self.assertEqual((root / "count.txt").read_text(), "1")
            with self.assertRaises(ValueError):
                assembler.assemble([helper], root / "empty.cc")

    def test_single_source_defaults_and_hash(self):
        compiler = module("generate_contracts")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = json.loads((ROOT / "contracts/add.json").read_text())
            path = root / "add.json"
            path.write_text(json.dumps(spec))
            compiler.generate(path, root / "first")
            first = (root / "first/add.h").read_text()
            self.assertIn("double alpha = 1.0", first)
            spec["attributes"][0]["default"] = 2.0
            path.write_text(json.dumps(spec))
            compiler.generate(path, root / "second")
            second = (root / "second/add.h").read_text()
            self.assertIn("double alpha = 2.0", second)
            self.assertNotEqual(first.splitlines()[0], second.splitlines()[0])

    def test_unknown_contract_rule_is_rejected(self):
        compiler = module("generate_contracts")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = json.loads((ROOT / "contracts/add.json").read_text())
            spec["rule"] = "invented"
            path = root / "add.json"
            path.write_text(json.dumps(spec))
            with self.assertRaises(ValueError):
                compiler.generate(path, root / "out")
            self.assertFalse((root / "out/add.h").exists())

    def test_duplicate_registration_anchor_rejected(self):
        assembler = module("assemble_providers")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "a.cc"
            second = root / "b.cc"
            first.write_text("INFINIOPS_REGISTER_PROVIDER(duplicate, factory)\n")
            second.write_text(first.read_text())
            with self.assertRaises(ValueError):
                assembler.assemble([first, second], root / "out.cc")
            self.assertFalse((root / "out.cc").exists())


if __name__ == "__main__":
    unittest.main()
