"""Offline checks for the finite LM/Tensor release profiles. No vendor runtime."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_base as base
import generate_contracts


class BaseProfiles(unittest.TestCase):
    def test_build_records_json_commands_with_real_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            inputs = root / "inputs.json"
            base.write(inputs, {"rt": str(root)})
            args = base.argparse.Namespace(inputs=inputs, out=root / "result", framework=None,
                                           configure_only=True, profile="a100/tensor")
            recipe = dict(generator="Ninja", cmake={"test": "${rt}"})
            product = {"dependencies": {"libinfinirt.so": "unused"}, "abi": 1}
            with patch.object(base, "check"), patch.object(base, "check_generated", return_value={}), \
                    patch.object(base.subprocess, "run") as run:
                base.build(args, product, recipe)
            recorded = json.loads((args.out / "commands.json").read_text())
            self.assertEqual(recorded, [run.call_args.args[0]])
            self.assertIn(str(args.out / "build"), recorded[0])

    def test_frozen_products(self):
        lock = base.read(base.LOCK)
        self.assertEqual(lock["schema"], 1)
        products = lock["products"]
        self.assertEqual(set(products), {
            f"{device}/{consumer}" for consumer in ("lm", "tensor")
            for device in ("a100", "ascend", "cambricon", "metax", "hygon")
        })
        expected = {"lm": "1b005e15ad3a0f965935a645d46f3b69abe12314",
                    "tensor": "703596a91fc20288d0cb17bd1993b011721ef378"}
        catalog = generate_contracts.load_catalog(sorted((ROOT / "contracts").rglob("*.json")))
        digests = {s["functional_name"]: hashlib.sha256(
            (generate_contracts.canonical_contract(s) + "\n").encode()).hexdigest() for s in catalog}
        for name, product in products.items():
            with self.subTest(profile=name):
                kind = name.split("/")[1]
                self.assertEqual(product["framework_revision"], expected[kind])
                recipe = base.read(base.recipe_file(name))
                options = recipe["cmake"]
                self.assertEqual(options["BUILD_TESTING"], "OFF")
                self.assertEqual(options["INFINIOPS_ENABLE_LEGACY"], "ON")
                self.assertEqual(options["INFINIOPS_PINNED_RT_SHA256"],
                                 product["dependencies"]["libinfinirt.so"])
                self.assertEqual(options["INFINIOPS_ENABLE_LM_COMPAT"] == "ON", kind == "lm")
                self.assertEqual("framework" in recipe, kind == "tensor")
                self.assertTrue(product["reference"]["recovery"])
                self.assertEqual(len(product["reference"]["artifacts"]), 2)
                paths = {k: "/inputs/" + k for k in base.parameters(recipe)}
                paths.update(source=ROOT.as_posix(), sdk="/new/sdk")
                for spec in (recipe, *([recipe["framework"]] if kind == "tensor" else [])):
                    argv = base.configure(spec, ROOT, "out", paths)
                    self.assertFalse(any("${" in arg for arg in argv))
                    self.assertEqual(len(argv), 7 + len(spec["cmake"]))
                for package in options.get("INFINIOPS_PACKAGE_PATHS", "").split(";"):
                    if package:
                        self.assertTrue((Path(package.replace("${source}", str(ROOT))) /
                                         "provider-package.cmake").is_file(), package)
                selected = product["contracts"]
                self.assertEqual(len(selected), product["contract_count"])
                self.assertEqual(len(set(selected)), len(selected))
                files = {fn + ".contract.json": digests[fn] for fn in selected}
                self.assertEqual(base.catalog_hash(files), product["contracts_sha256"])

    def test_changed_dependency_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            sdk = Path(temp)
            library = sdk / "vendor.so"
            library.write_bytes(b"reference")
            product = {"dependencies": {"vendor.so": base.digest(library)}}
            inputs = {"libraries": {"vendor.so": str(library)}}
            self.assertEqual(base.verify_libraries(product, inputs, sdk, False), product["dependencies"])
            library.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "locked input"):
                base.verify_libraries(product, inputs, sdk, False)

    def test_abi_and_catalog_must_both_match(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "contracts").mkdir()
            header = root / "abi_config.h"
            header.write_text("#define INFINIOPS_SDK_LIBSTDCXX_ABI 1\n")
            product = dict(abi=0, contract_count=0, contracts_sha256=base.catalog_hash({}))
            with self.assertRaisesRegex(ValueError, "ABI"):
                base.check_generated(root, product)
            product["abi"] = 1
            base.check_generated(root, product)
            (root / "contracts/extra.contract.json").write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "inventory"):
                base.check_generated(root, product)


if __name__ == "__main__":
    unittest.main()
