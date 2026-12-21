"""Offline checks for the finite LM/Tensor release profiles. No vendor runtime."""
import hashlib
import subprocess
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import build_base as base
import generate_contracts


class BaseProfiles(unittest.TestCase):
    def test_tensor_requires_matching_headers_library_and_abi(self):
        with tempfile.TemporaryDirectory() as temp:
            build = Path(temp)
            sdk = build / "sdk"
            header = sdk / "include/infini/ops.h"
            header.parent.mkdir(parents=True)
            header.touch()
            cache = build / "CMakeCache.txt"
            lines = [
                "USE_INFINIOPS_KERNELS:BOOL=ON",
                f"INFINIOPS_INCLUDE_DIR:PATH={sdk.as_posix()}/include",
                f"INFINIOPS_LIBRARY:FILEPATH={sdk.as_posix()}/lib/libinfiniops.so",
                "INFINIOPS_CXX11_ABI:STRING=1",
            ]
            cache.write_text("\n".join(lines))
            base.check_tensor_cache(build, sdk, 1)
            for i, wrong in enumerate(("OFF", "/old/include", "/old/libinfiniops.so", "0")):
                key = lines[i].split(":")[0]
                for replacements in ([], [lines[i].split("=")[0] + "=" + wrong], [lines[i]] * 2):
                    with self.subTest(key=key, replacements=replacements):
                        cache.write_text("\n".join(lines[:i] + replacements + lines[i + 1:]))
                        with self.assertRaisesRegex(ValueError, key):
                            base.check_tensor_cache(build, sdk, 1)

    def test_wheel_requires_exact_sdk_payload_for_profile(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "lib").mkdir()
            wheel = root / "infinilm.whl"
            binary = b"\x7fELFfixture"
            (root / "lib/libinfiniops.so").write_bytes(binary)
            payload = {
                "_infinilm.test.so": binary,
                "infinilm/_lib/libinfinilm_runtime.so": binary,
                "infinilm/licenses/InfiniOps/LICENSE": b"license",
                "infinilm/licenses/InfiniOps/THIRD_PARTY.txt": b"notice",
                "infinilm/_lib/libinfiniops.so": binary,
            }
            stage = root / "python"
            (stage / "infinilm/_lib").mkdir(parents=True)
            (stage / "_infinilm.test.so").write_bytes(binary)
            (stage / "infinilm/_lib/libinfinilm_runtime.so").write_bytes(binary)

            def verify(entries, deps):
                with zipfile.ZipFile(wheel, "w") as archive:
                    for path, data in entries.items():
                        archive.writestr(path, data)
                base.check_lm_wheel(wheel, root, deps, stage)

            deps = {"external.so": "external"}
            for names in (("libinfinirt.so", "libinfiniccl.so"), ("sampling.so", "libtvm_ffi.so")):
                for name in names:
                    payload["infinilm/_lib/" + name] = binary
                    deps[name] = hashlib.sha256(binary).hexdigest()
                verify(payload, deps)
                for path in payload:
                    with self.subTest(missing=path), self.assertRaises(ValueError):
                        verify({k: v for k, v in payload.items() if k != path}, deps)
                    if path.endswith(".so"):
                        with self.subTest(changed=path), self.assertRaisesRegex(ValueError, path.split("/")[-1]):
                            verify({**payload, path: binary + b"wrong"}, deps)
            with self.assertRaisesRegex(ValueError, "misplaced"):
                verify({**payload, "old/libinfinirt.so": binary}, deps)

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

    @unittest.skipUnless(sys.platform.startswith("linux"), "ELF product recipes require Linux")
    def test_linked_libraries_are_the_files_used_by_the_linker(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            name = "libexample.so"
            for label, value in (("locked", 1), ("wrong", 2)):
                directory = root / label
                directory.mkdir()
                target = directory / "vendor.so.2"
                subprocess.run(["cc", "-shared", "-fPIC", "-x", "c", "-",
                                "-Wl,-soname,libexample.so.2", "-o", target],
                               input=f"int value(void) {{return {value};}}", text=True, check=True)
                (directory / name).symlink_to(target.name)
            locked = {name: base.digest(root / "locked" / name)}
            log = root / "trace"
            product = root / "libconsumer.so"
            def link(directory):
                command = ["cc", "-shared", "-fPIC", "-x", "c", "-", "-L", root / directory,
                           "-lexample", "-o", product, base.trace_environment({})["LDFLAGS"]]
                base.traced_build(subprocess.run, command, log, check=True, text=True,
                                  input="extern int value(void); int run(void) { return value(); }")
                return base.verify_link_inputs(root, log, [product], locked, required=set())
            self.assertEqual(link("locked"), locked)
            log.write_text("")
            with self.assertRaisesRegex(ValueError, "Missing actual link inputs"):
                base.verify_link_inputs(root, log, [product], locked, required=set())
            with self.assertRaisesRegex(ValueError, "changed locked input"):
                link("wrong")

    @unittest.skipUnless(sys.platform.startswith("linux"), "ELF product recipes require Linux")
    def test_link_aliases_and_script_redirection(self):
        alias, key = next(iter(base.read(base.recipe_file("metax/lm"))["link_aliases"].items()))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            good, other = root / "good", root / "other"
            for i, path in enumerate((good, other)):
                path.mkdir()
                subprocess.run(["cc", "-fPIC", "-shared", "-x", "c", "-", "-o", path / alias],
                               input=f"int value(void) {{return {i};}}", text=True, check=True)
            product, log = root / "libconsumer.so", root / "trace"
            locked = {key: base.digest(good / alias)}

            def link(first):
                command = ["cc", "-shared", "-fPIC", "-x", "c", "-", "-L", first, "-L", good,
                           "-l:" + alias, "-o", product, base.trace_environment({})["LDFLAGS"]]
                base.traced_build(subprocess.run, command, log, check=True, text=True,
                                  input="extern int value(void); int run(void) { return value(); }")
                return base.verify_link_inputs(root, log, [product], locked, required={key}, aliases={alias: key})

            self.assertEqual(link(good), locked)
            with self.assertRaisesRegex(ValueError, "changed locked input"):
                link(other)
            (other / alias).rename(other / "libredirect.so")
            (other / alias).write_text(f"INPUT({other}/libredirect.so)")
            with self.assertRaisesRegex(ValueError, "Missing actual link inputs"):
                link(other)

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
                self.assertLessEqual(set(recipe.get("link_aliases", {}).values()),
                                     set(recipe.get("direct_libraries", [])))
                self.assertLessEqual(set(recipe.get("direct_libraries", [])), product["dependencies"].keys())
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
