import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ContractTests(unittest.TestCase):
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
