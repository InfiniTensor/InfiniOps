import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from fixed_inputs import fixed_inputs, has_fixed_profile


def module(name):
    sys.path.insert(0, str(ROOT / "tools"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ContractTests(unittest.TestCase):
    def test_ordered_signatures_preserve_all_catalog_identities(self):
        compiler = module("generate_contracts")
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "compact.json"
            for path in sorted((ROOT / "contracts").rglob("*.json")):
                with self.subTest(contract=path.stem):
                    spec = compiler.read_contract(path)
                    short = compiler.compact_contract(spec, local_rule=True)
                    self.assertIn("signature", short)
                    declaration = compiler.read_json(path)
                    # Both public shorthands are supported. Explicit shared
                    # rules from --compact must remain usable after a rename.
                    self.assertTrue("signature" in declaration or "elementwise" in declaration)
                    self.assertEqual(compiler.expand_rule(declaration), compiler.expand_rule(short))
                    copy.write_text(json.dumps(short), encoding="utf-8")
                    self.assertEqual(compiler.canonical_contract(compiler.read_contract(copy)),
                                     compiler.canonical_contract(spec))

    def test_compact_export_is_standalone(self):
        compiler = module("generate_contracts")
        src = ROOT / "contracts/linear_algebra/matmul.json"
        command = [sys.executable, "-B", compiler.__file__, "--compact", "--contract", str(src)]
        compact = json.loads(subprocess.check_output(command))
        self.assertEqual(compact["signature"], ["input", "other", {"write": "out"}])
        self.assertEqual(compact["rule"], "matmul_v1")
        self.assertEqual(compiler.expand_rule(compact), compiler.read_contract(src))
        self.assertNotEqual(subprocess.run([*command, "--include-root", "unused"],
                                           capture_output=True).returncode, 0)

    def test_signature_preserves_order_and_rejects_ambiguous_roles(self):
        compiler = module("generate_contracts")
        declaration = dict(id="example.test_step", version=1, overload="Update",
                           signature=[{"readwrite": "state"}, "x", {"read": "bias", "optional": True},
                                      {"read": "ids", "placement": "host"}, {"write": "out"}],
                           rule={"file": "update_group_v2", "function": "step"},
                           dtypes=["float32"], semantics="Update state", limits="Distinct buffers")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "update.json"

            def parse(**changes):
                path.write_text(json.dumps({**declaration, **changes}))
                return compiler.read_contract(path)

            spec = parse()
            self.assertEqual(spec["cpp_name"], "TestStep")
            self.assertEqual([t["name"] for t in spec["tensors"]], ["state", "x", "bias", "ids", "out"])
            self.assertEqual(spec["rule"], dict(header="infini/ops/rules/update_group_v2.h",
                                                symbol="infini::ops::rules::step", version=2))
            for changes in (dict(tensors=[]), dict(elementwise="binary"), dict(signature=[]),
                            dict(signature=[{"write": "out", "read": "x"}]),
                            dict(signature=["x", {"write": "x"}]),
                            dict(signature=[{"read": "x", "access": "write"}]),
                            dict(signature=[{"write": "out", "placement": "host"}]),
                            dict(rule="unversioned"), dict(rule="binary_broadcast"),
                            dict(rule={"file": "../invalid_v1", "function": "run"}),
                            dict(rule={"file": "group_v1", "function": "class"}),
                            dict(rule={"file": "group_v1", "function": "a::run"})):
                with self.subTest(changes=changes), self.assertRaises(ValueError):
                    parse(**changes)

    def test_dtype_probes_preserve_reference_and_never_rewrite_inputs(self):
        variants = module("dtype_variants")
        spec = {"dtypes": ["float32", "float16", "bfloat16", "int8", "uint8"],
                "tensors": [{"name": "x", "access": "read"}, {"name": "y", "access": "write"}]}
        case = {"name": "double", "x": {"shape": [2], "values": [1, 2]},
                "y": {"shape": [2], "values": [-5, -5], "expected": [2, 4]}, "attributes": {}}
        original = json.dumps(case)
        probes = variants.additional_cases(spec, [case])
        self.assertEqual(json.dumps(case), original)
        self.assertEqual({x["x"]["dtype"] for x in probes}, {"float16", "bfloat16"})
        for probe in probes:
            self.assertEqual(probe["x"]["dtype"], probe["y"]["dtype"])
            self.assertEqual(probe["y"]["expected"], [2, 4])
        for unsafe in (dict(case, views={"y": "x"}), dict(case, expect_reject=True),
                       dict(case, x={"shape": [2], "values": [1, 16777217]}),
                       dict(case, x={"shape": [2], "values": [1, 0.1]})):
            self.assertEqual(variants.additional_cases(spec, [unsafe]), [])

    def test_rounded_oracle_cannot_certify_a_wider_result(self):
        variants = module("dtype_variants")
        spec = {"dtypes": ["float32", "float64", "int32"],
                "tensors": [{"name": "x", "access": "read"}, {"name": "out", "access": "write"}]}
        # 4097 squared rounds to 16785408 in FP32. The FP64 answer is 16785409.
        case = {"name": "square", "attributes": {}, "x": {"shape": [1], "values": [4097]},
                "out": {"shape": [1], "values": [0], "expected": [16785408], "atol": 0}}
        self.assertEqual(variants.additional_cases(spec, [case]), [])

    def test_dtype_probe_preserves_scalar_precision(self):
        variants = module("dtype_variants")
        spec = module("generate_contracts").read_contract(ROOT / "contracts/arithmetic/mul_scalar.json")
        case = {"name": "mul", "attributes": {"alpha": 0.1},
                "input": {"shape": [1], "values": [3]},
                "out": {"shape": [1], "values": [0], "expected": [0.30000001192092896]}}
        # Rounding alpha before multiplication differs from rounding the product.
        self.assertEqual(variants.additional_cases(spec, [case]), [])
        spec["invocation"] = spec.pop("attributes")
        case["invocation"] = case.pop("attributes")
        self.assertEqual(variants.additional_cases(spec, [case]), [])
        case["invocation"]["alpha"] = 0.5
        case["out"]["expected"] = [1.5]
        self.assertEqual(len(variants.additional_cases(spec, [case])), 2)

    def test_integer_widening_and_host_controls_need_separate_cases(self):
        variants = module("dtype_variants")
        spec = {"dtypes": ["uint8", "uint16"],
                "tensors": [{"name": "x", "access": "read"}, {"name": "out", "access": "write"}]}
        case = {"name": "square", "attributes": {},
                "x": {"dtype": "uint8", "storage": "integer", "shape": [1], "values": [20]},
                "out": {"dtype": "uint8", "storage": "integer", "shape": [1],
                        "values": [0], "expected": [144]}}
        # 20 squared wraps to 144 in uint8 but is 400 in uint16.
        self.assertEqual(variants.additional_cases(spec, [case]), [])
        case["x"].update(dtype="uint16", values=[3])
        case["out"].update(dtype="uint16", expected=[9])
        self.assertEqual(len(variants.additional_cases(spec, [case])), 1)
        spec["tensors"][0]["placement"] = "host"
        self.assertEqual(variants.additional_cases(spec, [case]), [])

    def test_integer_probe_requires_integer_reference(self):
        variants = module("dtype_variants")
        spec = {"dtypes": ["float32", "int32", "uint8"],
                "tensors": [{"name": "out", "access": "write"}]}
        case = {"name": "fill", "out": {"shape": [1], "values": [-37], "expected": [1]}}
        self.assertEqual(variants.additional_cases(spec, [case]), [])
        case["out"].update(dtype="int32", storage="integer")
        probe, = variants.additional_cases(spec, [case])
        self.assertEqual(probe["out"]["dtype"], "uint8")
        self.assertNotEqual(probe["out"]["values"], probe["out"]["expected"])
        spec["attributes"] = [{"name": "scalar", "default": 3.99999999}]
        self.assertEqual(variants.additional_cases(spec, [case]), [])

    def test_dtype_probes_keep_mixed_state_and_index_types(self):
        variants = module("dtype_variants")
        path = "quantization/per_tensor_quant_i8.json"
        spec = module("generate_contracts").read_contract(ROOT / "contracts" / path)
        data = json.loads((ROOT / "suites" / path).read_text())
        probes = variants.additional_cases(spec, data["cases"])
        mixed = [v for v in probes if v["scale"].get("dtype", "float32") == "float32"]
        self.assertEqual({v["x"]["dtype"] for v in mixed}, {"float16", "bfloat16"})
        self.assertTrue(all(v["packed"]["dtype"] == "int8" for v in mixed))
        self.assertEqual(variants._number(1.00390625, "bfloat16"), 1.0)
        self.assertEqual(variants._number(1.01171875, "bfloat16"), 1.015625)

    def test_mandatory_rejections_match_only_the_exact_typed_call(self):
        variants = module("dtype_variants")
        path = "quantization/per_tensor_quant_i8.json"
        spec = module("generate_contracts").read_contract(ROOT / "contracts" / path)
        suite = module("generate_suites").read_suite(ROOT / "suites" / path)
        cases = suite["cases"]
        derived = variants.additional_cases(spec, cases)
        checked = variants.additional_cases(spec, cases, shared_cases=suite["shared_cases"])
        # The state must stay FP32. Legal probes retain their exact ID and golden.
        self.assertEqual(checked, [c for c in derived if c["scale"].get("dtype", "float32") == "float32"])
        self.assertEqual({c["x"]["dtype"] for c in checked}, {"float16", "bfloat16"})
        mandatory = [c for c in suite["shared_cases"] if not c.get("expect_reject")]
        self.assertEqual({c["x"]["dtype"] for c in mandatory}, {"float16", "bfloat16"})
        for c in mandatory:
            self.assertEqual(c["scale"].get("dtype", "float32"), "float32")
            self.assertEqual(c["packed"]["dtype"], "int8")
            self.assertNotEqual(c["scale"]["values"], c["scale"]["expected"])
        rejected = next(c for c in suite["shared_cases"] if c.get("expect_reject"))
        changed = dict(rejected, x=dict(rejected["x"], values=[0] * len(rejected["x"]["values"])))
        for other in (changed, dict(rejected, attributes={"is_static": True}),
                      dict(rejected, packed=dict(rejected["packed"], expected=[0] * 4))):
            self.assertEqual(variants.additional_cases(spec, cases, shared_cases=[other]), derived)
        # The mandatory negative is still emitted and must fail in Contract::validate.
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            module("generate_suites").generate([ROOT / "contracts" / path], [ROOT / "suites" / path],
                                              None, runner_output_dir=out)
            source = (out / "infiniops_runner_cases_0.cc").read_text().splitlines()
            for case in suite["shared_cases"]:
                digest = module("runner_codegen").canonical_case_hash(suite["contract"], case)
                line, = [s for s in source if digest in s]
                self.assertTrue(line.endswith("true, false, false});" if case.get("expect_reject")
                                               else "false, false, false});"))

    def test_release_suite_is_append_only(self):
        validate = module("check_operator_catalog").check_suite
        original = {"contract": "demo", "cases": [{"name": "first", "atol": 0, "expected": [7]}]}
        validate(original, {**original, "cases": [*original["cases"], {"name": "extra"}]}, "example")
        merged = {"contract": "successor", "cases": [], "session_cases": original["cases"]}
        validate(original, merged, "example", migrated=True)
        for before, migrated in ((original, True), (merged, False)):
            with self.assertRaisesRegex(ValueError, "released case"):
                validate(before, dict(merged, session_cases=[]), "example", migrated=migrated)
        external = dict(original, external_driver="example.tensor")
        dual = dict(external, component={"format": "tensor_cases"})
        validate(external, dual, "example")
        for changed in (dict(dual, external_driver="other.tensor"), external, original):
            with self.assertRaisesRegex(ValueError, "released"):
                validate(dual, changed, "example")
        for change in ({"cases": []}, {"contract": "another"},
                       {"cases": [{"name": "first", "atol": 1, "expected": [7]}]}):
            with self.assertRaisesRegex(ValueError, "released"):
                validate(original, {**original, **change}, "example")

    def test_default_names_are_independent_of_profile_and_order(self):
        cg = module("generate_contracts")
        root = ROOT / "contracts/activation"
        old, new = cg.load_catalog([root / "silu_and_mul_staged_sigmoid.json", root / "silu_and_mul_staged.json"])
        self.assertEqual(cg.current_interface([new, old]), cg.current_interface([old, new]))
        self.assertNotIn("using functional::silu_and_mul_staged;", cg.current_interface([old]))
        self.assertIn("using functional::silu_and_mul_staged;", cg.current_interface([new]))
        self.assertIn("using functional::silu_and_mul_staged_sigmoid;", cg.current_interface([old]))
        self.assertNotEqual(cg.canonical_contract(new), cg.canonical_contract(old))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "renamed.json"
            for invalid in ({"rule_function": "another_rule"}, {"version": 1}, {"cpp_name": "a::b"}):
                spec = dict(new, published_names={**new["published_names"], **invalid})
                path.write_text(json.dumps(spec))
                with self.assertRaises(ValueError):
                    cg.read_contract(path)

    def test_specializations_never_occupy_a_missing_default(self):
        cg = module("generate_contracts")
        specs = cg.load_catalog(sorted((ROOT / "contracts").glob("*/*.json")))
        for spec in specs:
            with self.subTest(key=cg.contract_key(spec)):
                name = spec["functional_name"]
                api = cg.current_interface([spec])
                self.assertIn(f"using functional::{name};", api)
                self.assertNotRegex(name, r"_v[0-9]+$")
                self.assertNotRegex(spec["cpp_name"], r"V[0-9]+$")
                for other in specs:
                    if other["id"] == spec["id"] and other != spec:
                        self.assertNotIn(f'using functional::{other["functional_name"]};', api)

    def test_public_sources_are_direct_tensor_cases(self):
        suites = module("generate_suites")
        for path in sorted((ROOT / "suites").glob("*/*.json")):
            with self.subTest(suite=path.stem):
                declaration = json.loads(path.read_text())
                self.assertEqual(declaration["component"], {"format": "tensor_cases"})
                self.assertIn("contract", declaration)
                if "generator" in declaration:
                    data = json.loads(suites._goldens(declaration["generator"])[path.stem])
                    self.assertIsInstance(data, list)
                    self.assertEqual(data, suites.read_suite(path)["cases"])

    def test_recipe_integrity_and_standalone_data(self):
        suites = module("generate_suites")
        source = ROOT / "suites"
        recipes = [path for path in source.rglob("*.json")
                   if "generator" in json.loads(path.read_text(encoding="utf-8"))]
        self.assertGreaterEqual(len(recipes), 14)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            contracts = [ROOT / "contracts" / path.relative_to(source) for path in recipes]
            suites.generate(contracts, recipes, output / "test.cc", output / "installed")
            for path in recipes:
                expanded = json.loads((output / "installed" / path.name).read_text(encoding="utf-8"))
                self.assertEqual(expanded, suites.read_suite(path))
                self.assertNotIn("generator", expanded)
            path = recipes[0]
            group = json.loads(path.read_text())["generator"]
            suites._goldens(group)[path.stem] += b" "
            with self.assertRaisesRegex(ValueError, "golden digest mismatch"):
                suites.read_suite(path)
            external = output / path.name
            shutil.copy(path, external)
            with self.assertRaisesRegex(ValueError, "invalid built-in fixture"):
                suites.read_suite(external)

    def test_tensor_case_port_cannot_shadow_lambda_binding(self):
        suites = module("generate_suites")
        for op in ("reduction/max_dim", "indexing/index_put_pairs"):
            spec = suites.load_catalog([ROOT / "contracts" / (op + ".json")])[0]
            case = suites.read_suite(ROOT / "suites" / (op + ".json"))["cases"][0]
            code = suites.emit_tensor_cases(spec, case, {"device": "cpu", "fixture": "testing::TensorCases"},
                                            runner_mode=True)
            self.assertNotIn("const auto& values =", code)
            self.assertIn("binding_0 = values.at(0)", code)

    def test_portable_interface_names_and_version_width(self):
        compiler = module("generate_contracts")
        fill = ROOT / "contracts/creation/fill.json"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "other.json"
            for change in ({"functional_name": "FillArgs"}, {"functional_name": "FillPlan"},
                           {"functional_name": "FILL"}, {"functional_name": "ALL"},
                           {"cpp_name": "id"}, {"cpp_name": "Tensor"}, {"version": 1 << 32},
                           {"rule": dict(compiler.read_contract(fill)["rule"], version=1 << 32)}):
                data = dict(compiler.read_contract(fill), id="example.other",
                            cpp_name="Other", functional_name="other")
                path.write_text(json.dumps(dict(data, **change)))
                with self.subTest(change=change), self.assertRaises(ValueError):
                    compiler.load_catalog([path, fill])

    def test_external_binary_suite_uses_declared_tensor_names(self):
        compiler, suites = module("generate_contracts"), module("generate_suites")
        fixture = ROOT / "tests/fixtures/new_operator"
        spec = json.loads((fixture / "mul.json").read_text())
        suite = json.loads((fixture / "mul_suite.json").read_text())
        names = {"input": "lhs", "other": "operand", "out": "result"}
        for tensor in spec["tensors"]:
            tensor["name"] = names[tensor["name"]]
        for case in suite["cases"]:
            for before, after in names.items():
                case[after] = case.pop(before)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            contract, cases = root / "mul.json", root / "cases.json"
            contract.write_text(json.dumps(spec))
            cases.write_text(json.dumps(suite))
            compiler.generate(contract, root / "headers")
            suites.generate([contract], [cases], root / "renamed.cc")
            suites.generate([fixture / "mul.json"], [fixture / "mul_suite.json"], root / "original.cc")
            self.assertEqual((root / "renamed.cc").read_bytes(), (root / "original.cc").read_bytes())

    def test_optional_first_tensor_suite_does_not_dereference_absent_value(self):
        compiler, suites = module("generate_contracts"), module("generate_suites")
        spec = module("generate_contracts").read_contract(ROOT / "contracts/attention/attention_with_kv_cache.json")
        suite = suites.read_suite(ROOT / "suites/attention/attention_with_kv_cache.json")
        optional = next(t for t in spec["tensors"] if t["name"] == "cache_seqlens")
        self.assertTrue(optional["optional"])
        spec["tensors"] = [optional] + [t for t in spec["tensors"] if t is not optional]
        suite["cases"] = [c for c in suite["cases"] if c["name"] == "fp16_implicit_full_capacity"]
        self.assertEqual(len(suite["cases"]), 1)
        self.assertIsNone(suite["cases"][0]["cache_seqlens"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            contract, cases = root / "attention.json", root / "cases.json"
            contract.write_text(json.dumps(spec))
            cases.write_text(json.dumps(suite))
            compiler.generate(contract, root / "headers")
            suites.generate([contract], [cases], root / "suite.cc")
            texts = "\n".join(p.read_text() for p in root.glob("*suite*.cc"))
            self.assertNotIn("values.front().value().device()", texts)
            self.assertIn("Device(Device::Type::kNvidia, 0)", texts)

    def test_published_catalog_keeps_old_contract_when_adding_a_version(self):
        generator = module("generate_contracts")
        base = ROOT / "contracts/activation/silu_and_mul_staged_sigmoid.json"
        extended = ROOT / "contracts/activation/silu_and_mul_staged.json"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            previous = root / "installed"
            generator.generate(base, previous)
            def generate(paths):
                generator.generate_catalog(paths, root / "headers", [], root / "catalog.cc", previous)

            generate([base, extended])
            self.assertTrue((root / "headers/silu_and_mul_staged_sigmoid.h").is_file())
            self.assertTrue((root / "headers/silu_and_mul_staged.h").is_file())

            with self.assertRaisesRegex(ValueError, r"released public contract is missing: infini.silu_and_mul_staged@1"):
                generate([extended])
            changed = root / "silu_and_mul_staged_sigmoid.json"
            spec = json.loads(base.read_text(encoding="utf-8"))
            spec["semantics"] += " Changed."
            changed.write_text(json.dumps(spec), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"released public contract changed: infini.silu_and_mul_staged@1"):
                generate([changed, extended])

    def test_generator_response_files_preserve_paths_and_output(self):
        fixtures = ROOT / "tests/fixtures/new_operator"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "澶栭儴 provider"
            root.mkdir()
            fixture_names = ("mul.json", "mul_suite.json", "mul.cc")
            for name in fixture_names:
                shutil.copyfile(fixtures / name, root / name)
            commands = {
                ROOT / "tools/generate_contracts.py": ["--contract", root / "mul.json", "--output",
                                       root / "headers", "--catalog-source", root / "catalog.cc"],
                ROOT / "tools/generate_suites.py": ["--contracts", root / "mul.json", "--suites",
                                    root / "mul_suite.json", "--output", root / "shared.cc"],
                ROOT / "tools/assemble_providers.py": ["--output", root / "assembly.cc", "--count-output",
                                       root / "count.txt", root / "mul.cc"],
            }
            frozen = ROOT / "legacy/frozen/infiniops-1ca4777"
            test_legacy = has_fixed_profile()
            if test_legacy:
                inventory = fixed_inputs() / "source-manifest.json"
                commands[ROOT / "legacy/tools/generate_compat.py"] = ["--source", frozen,
                                    "--mapped-inventory", inventory, "--mapping-root", ROOT / "legacy/lm/mappings",
                                    "--output", root / "compat", "--operators", "Add"]
            outputs = []
            for generator, args in commands.items():
                command = [sys.executable, "-B", "-X", "utf8", generator]
                response = root / f"{generator.stem}.rsp"
                response.write_text("\n".join(map(str, args)) + "\n", encoding="utf-8")
                subprocess.run([*command, f"@{response}"], check=True, capture_output=True)
                outputs.append((command, args))

            def generated_files():
                return {path.relative_to(root): path.read_bytes() for path in root.rglob("*")
                        if path.is_file() and path.suffix != ".rsp"
                        and path not in {root / name for name in fixture_names}}

            expected = generated_files()
            self.assertIn(Path("catalog.cc"), expected)
            if test_legacy:
                self.assertIn(Path("compat/compat-catalog.json"), expected)
            for path in expected:
                (root / path).unlink()
            for command, args in outputs:
                subprocess.run([*command, *args], check=True, capture_output=True)
            self.assertEqual(generated_files(), expected)

    def test_legacy_declaration_fragment_keeps_existing_dispatch(self):
        legacy = ROOT / "legacy"
        tensor_dispatch = legacy / "infini_tensor/legacy-dispatch.json"
        tensor_inventory = legacy / "infini_tensor/legacy-inventory.json"
        if not (tensor_inventory.is_file() and has_fixed_profile()):
            self.skipTest("requires both legacy source profiles")
        lm_inventory = fixed_inputs() / "source-manifest.json"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            profile = json.loads(tensor_dispatch.read_text(encoding="utf-8"))
            common = [sys.executable, "-B", legacy / "tools/generate_compat.py",
                      "--source", legacy / "frozen/infiniops-1ca4777", "--mapped-inventory", lm_inventory,
                      "--mapping-root", legacy / "lm/mappings"]
            lm_dispatch = legacy / "lm/legacy-dispatch.json"
            catalogs = []
            for name, extra in (
                ("lm", []),
                ("combined", ["--inventory", tensor_inventory, "--additional-source",
                              legacy / "frozen/infiniops-f43ba8c"]),
            ):
                output = root / name
                subprocess.run([*common, "--output", output, *extra], check=True, capture_output=True)
                catalog_file = output / "compat-catalog.json"
                catalogs.append(json.loads(catalog_file.read_text(encoding="utf-8")))
                command = [sys.executable, "-B", legacy / "tools/generate_dispatch_compat.py",
                           "--catalog", catalog_file, "--profile", lm_dispatch,
                           "--header", output / "dispatch.h", "--source", output / "dispatch.cc"]
                if name == "combined":
                    command.extend(["--profile", tensor_dispatch])
                subprocess.run(command, check=True, capture_output=True)
            added = [entry for entry in catalogs[1] if entry["class_name"] in profile]
            self.assertEqual(len(added), 12)
            self.assertEqual([entry for entry in catalogs[1] if entry["class_name"] not in profile], catalogs[0])
            for file in ("dispatch.h", "dispatch.cc"):
                original = (root / "lm" / file).read_text(encoding="utf-8").splitlines()
                augmented = (root / "combined" / file).read_text(encoding="utf-8").splitlines()
                exports = [prefix + name + "(" for name in profile
                           for prefix in ("Call", "ActiveImplementationIndicesFor")]
                self.assertEqual([line for line in augmented
                                  if not any(symbol in line for symbol in exports)], original)
                if file == "dispatch.h":
                    for cls, signatures in profile.items():
                        symbol = f"Call{cls}("
                        count = len(signatures) if isinstance(signatures[0], list) else 1
                        self.assertEqual(sum(symbol in line for line in augmented), count, cls)
                        indices = f"ActiveImplementationIndicesFor{cls}("
                        self.assertEqual(sum(indices in line for line in augmented), 1, cls)
            overlap = subprocess.run([*command, "--profile", tensor_dispatch], capture_output=True,
                                     text=True)
            self.assertNotEqual(overlap.returncode, 0)
            self.assertIn("Legacy dispatch profiles overlap: AvgPool2d", overlap.stderr)
            duplicate = root / "duplicate-signature.json"
            duplicate.write_text(json.dumps({"Clip": [profile["Clip"][0]] * 2}), encoding="utf-8")
            rejection = subprocess.run([*command[:-2], "--profile", duplicate],
                                       capture_output=True, text=True)
            self.assertNotEqual(rejection.returncode, 0)
            self.assertIn("duplicate compatibility signature for Clip", rejection.stderr)
            cpu_slots = legacy / "infini_tensor/cpu-aten-slots.json"
            operators = json.loads(cpu_slots.read_text(encoding="utf-8"))
            args = [*common, "--inventory", tensor_inventory, "--additional-source",
                    legacy / "frozen/infiniops-f43ba8c", "--operators", *operators]
            for name, extra in (("ordinals", []), ("cpu", ["--fixed-cpu-slots", cpu_slots])):
                output = root / name / "include"
                subprocess.run([*args, "--output", output, *extra], check=True, capture_output=True)
                bridge = (output.parent / "src/compat_avg_pool2d.cc").read_text(encoding="utf-8")
                self.assertEqual("config.implementation_index() != fixed_cpu_slot" in bridge, name == "cpu")

    def test_shared_suite_sources_preserve_device_selection_and_remove_old_chunks(self):
        generator = module("generate_suites")
        generator.CASES_PER_SOURCE = 1
        sample = ROOT / "tests/fixtures/new_operator"
        name = "top_k_top_p_sampling_from_logits.json"
        gpu_contract = ROOT / "contracts/sampling" / name
        gpu_suite = ROOT / "suites/sampling" / name
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            main, chunks = root / "main.cc", root / "chunks"
            generator.generate([sample / "mul.json", gpu_contract],
                               [sample / "mul_suite.json", gpu_suite], main, chunk_dir=chunks)
            cpu = sorted(chunks.glob("*_cpu_*.cc"))
            nvidia = sorted(chunks.glob("*_nvidia_*.cc"))
            self.assertEqual(len(cpu), 2)
            self.assertTrue(nvidia)
            self.assertIn("#include <infini/ops/contracts/example_mul.h>", cpu[0].read_text())
            self.assertNotIn("infini/ops/functional.h", cpu[0].read_text())
            self.assertTrue(nvidia[0].read_text().startswith("#ifdef INFINIOPS_PUBLIC_SUITE_NVIDIA"))
            dispatch = main.read_text()
            self.assertIn("if (run_nvidia)", dispatch)
            for source in [*cpu, *nvidia]:
                self.assertEqual(dispatch.count(f"{source.stem}(registry);"), 1)
            generator.CASES_PER_SOURCE = 2
            generator.generate([sample / "mul.json"], [sample / "mul_suite.json"],
                               main, chunk_dir=chunks)
            self.assertEqual(list(chunks.glob("*.cc")), [])
            self.assertIn("PASS public_suites=1 cases=2", main.read_text())

    def test_sampling_invocation_scalars_and_host_placement(self):
        contracts, suites = module("generate_contracts"), module("generate_suites")
        name = "top_k_top_p_sampling_from_logits"
        contract = ROOT / f"contracts/sampling/{name}.json"
        suite = ROOT / f"suites/sampling/{name}.json"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            contracts.generate(contract, output)
            header = (output / f"{name}.h").read_text()
            self.assertIn("std::optional<int64_t> seed = std::nullopt;", header)
            self.assertNotIn("args.seed", header.split("static Support validate")[0])
            self.assertIn("check_tensor(&args.top_k, false, true)", header)
            self.assertIn("has_matching_strides(*tensor)", header)
            self.assertIn("check_tensor(&args.out)", header)
            suites.generate([contract], [suite], output / "suite.cc")
            call = (output / "suite.cc").read_text()
            self.assertIn("std::optional<int64_t>{-123LL}, std::optional<int64_t>{17LL}", call)
            for mutation in (lambda d: d["tensors"][3].update(placement="host"),
                             lambda d: d["invocation"][0].update(name="top_k_first"),
                             lambda d: d["invocation"][0].update(type="Tensor")):
                data = contracts.read_contract(contract)
                mutation(data)
                invalid = output / "invalid.json"
                invalid.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    contracts.read_contract(invalid)
            for mutation in (lambda d: d["cases"][0]["top_k"].pop("placement"),
                             lambda d: d["cases"][0]["out"].update(placement="host"),
                             lambda d: d["cases"][0]["invocation"].update(extra=1)):
                data = json.loads(suite.read_text())
                mutation(data)
                invalid = output / "invalid-suite.json"
                invalid.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    suites.generate([contract], [invalid], output / "bad.cc")

    def test_external_suite_is_validated_and_installed_without_generated_execution(self):
        suites = module("generate_suites")
        contract = ROOT / "contracts/creation/fill_from_tensor.json"
        suite = ROOT / "suites/creation/fill_from_tensor.json"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            shared = output / "shared.cc"
            suites.generate([contract], [suite], shared, suite_output_dir=output / "fixtures")
            packaged = json.loads((output / "fixtures/fill_from_tensor.json").read_text())
            self.assertEqual(packaged, json.loads(suite.read_text()))
            self.assertIn("public_suites=0 cases=0 external_suites_not_run=1", shared.read_text())
            self.assertNotIn("functional::fill_from_tensor", shared.read_text())
            invalid = output / "invalid.json"
            for mutation in (lambda d: d.update(external_driver="../cpu"),
                             lambda d: d.update(component={}),
                             lambda d: d["cases"][0]["value"].update(values=[1 << 63])):
                data = json.loads(suite.read_text())
                mutation(data)
                invalid.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    suites.generate([contract], [invalid], shared)

    def test_named_ieee_inputs_are_read_only_and_float32(self):
        import generate_suites as suites
        source = {"shape": [3], "values": ["nan", "+inf", "-inf"], "dtype": "float32"}
        suites.check_tensor(source, False, ["float32"])
        code = suites.tensor_values(source["values"])
        self.assertIn("quiet_NaN()", code)
        self.assertIn("-std::numeric_limits<float>::infinity()", code)
        for dtype in ("float16", "float64", "int32", "bool"):
            with self.assertRaises(ValueError):
                suites.check_tensor(dict(source, dtype=dtype), False, [dtype])
        for bad in (float("nan"), float("inf"), "NAN", "expression()"):
            with self.assertRaises(ValueError):
                suites.check_tensor(dict(source, shape=[1], values=[bad]), False, ["float32"])
        with self.assertRaises(ValueError):
            suites.check_tensor(dict(source, values=[0, 0, 0], expected=source["values"]), True, ["float32"])

    def test_exact_integer_tensor_fixture_storage_and_codegen(self):
        suites = module("generate_suites")
        values = [-2147483648, -2004318072, 2147483647]
        raw = {"values": values, "expected": values, "shape": [3], "dtype": "int32", "storage": "integer"}
        suites.check_tensor(raw, True, ["int32"])
        self.assertIn("-2004318072LL", suites.integer_tensor_values(values))
        compact = {"count": 3, "fill": -(1 << 63), "updates": [[2, (1 << 63) - 1]]}
        suites.check_tensor(dict(raw, values=compact, expected=compact, dtype="int64"), True, ["int64"])
        self.assertIn("testing::integer_values", suites.integer_tensor_values(compact))
        for updates in ({"dtype": "float32"}, {"values": [1.0, 2, 3]}, {"values": [True, 2, 3]},
                        {"values": [1 << 31, 2, 3]}, {"storage": "expression"}):
            with self.assertRaises(ValueError):
                suites.check_tensor(dict(raw, **updates), True, ["float32", "int32"])
        without_integer = dict(raw)
        del without_integer["storage"]
        with self.assertRaisesRegex(ValueError, "exact in its fixture storage"):
            suites.check_tensor(without_integer, True, ["int32"])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "w4.cc"
            suites.generate([ROOT / "contracts/quantization/w4_marlin_repack.json"],
                [ROOT / "suites/quantization/w4_marlin_repack.json"], output)
            self.assertIn("testing::integer_values", output.read_text())
            self.assertIn("nvidia_public_suites=1 cases=6", output.read_text())

    def test_integer_tensor_boundaries(self):
        suites = module("generate_suites")
        for dtype, bits in suites.INTEGER_WIDTHS.items():
            signed = dtype.startswith("int")
            hi = (1 << (bits - int(signed))) - 1
            lo = -hi - 1 if signed else 0
            data = {"count": 2, "fill": lo, "updates": [[1, hi]]}
            raw = dict(values=data, expected=[lo, hi], dtype=dtype, storage="integer", shape=[2])
            suites.check_tensor(raw, True, [dtype])
            self.assertIn(str(hi) + ("LL" if signed else "ULL"),
                          suites.integer_tensor_values(data, not signed))
            for bad in (lo - 1, hi + 1, 1.5, True):
                with self.assertRaises(ValueError):
                    suites.check_tensor(dict(raw, expected=[lo, bad]), True, [dtype])

    def test_compact_tensor_cases_preserve_data_and_dtype_checks(self):
        suites = module("generate_suites")
        data = {"count": 4, "fill": 0, "updates": [[1, 2], [3, -1]]}
        self.assertEqual(suites.expand_tensor_values(data), [0, 2, 0, -1])
        self.assertIn("testing::filled_values(4, 0.0f", suites.tensor_values(data))
        self.assertEqual(suites.tensor_values([1, 2]), suites.numbers([1, 2]))
        bad = [dict(data, count=True), dict(data, count=1000001),
               dict(data, updates=[[1, 2], [1, 3]]), dict(data, updates=[[-1, 0]]),
               dict(data, updates=[[4, 0]]), dict(data, fill="execute()"),
               dict(data, updates=[[1, float("inf")]])]
        for value in bad:
            with self.assertRaises(ValueError):
                suites.tensor_values(value)
        with self.assertRaisesRegex(ValueError, "reduced floating"):
            suites.check_tensor({"shape": [1], "dtype": "float16",
                "values": {"count": 1, "fill": 65505, "updates": []}}, dtype_domain=["float16"])
        with self.assertRaisesRegex(ValueError, "integer tensor-case"):
            suites.check_tensor({"shape": [1], "dtype": "int32",
                "values": {"count": 1, "fill": .5, "updates": []}}, dtype_domain=["int32"])
        with self.assertRaisesRegex(ValueError, "strided span"):
            suites.check_tensor({"shape": [5], "values": data}, dtype_domain=["float32"])
        with self.assertRaisesRegex(ValueError, "golden cardinality"):
            suites.check_tensor({"shape": [4], "values": data, "expected": []}, True, ["float32"])

    def test_float64_tensor_case_retains_binary64_values(self):
        suites = module("generate_suites")
        value = 1.0000000000000002
        compact = {"count": 2, "fill": 1e200, "updates": [[1, value]]}
        suites.check_tensor({"shape": [2], "dtype": "float64", "values": compact},
                            dtype_domain=["float64"])
        emitted = suites.tensor_values(compact, double_precision=True)
        self.assertIn("testing::filled_double_values(2, 1e+200", emitted)
        self.assertIn("1.0000000000000002}", emitted)
        with self.assertRaisesRegex(ValueError, "float32-range"):
            suites.check_tensor({"shape": [2], "dtype": "float32", "values": compact},
                                dtype_domain=["float32"])

    def test_tensor_lists_own_metadata_and_flatten_shared_storage(self):
        contracts, suites = module("generate_contracts"), module("generate_suites")
        contract = ROOT / "contracts/movement/cat.json"
        suite = ROOT / "suites/movement/cat.json"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            contracts.generate(contract, output)
            header = (output / "cat.h").read_text()
            self.assertIn("std::vector<Tensor> inputs;", header)
            self.assertIn("#include <infini/ops/detail/dtype.h>", header)
            self.assertIn("is_boolean_dtype(tensor->dtype())", header)
            self.assertNotIn("DataType::kBool", header)
            self.assertIn("std::tuple<TensorListMetadata, TensorMetadata>", header)
            self.assertIn("matches_tensor_list_metadata(args.inputs", header)
            suites.generate([contract], [suite], output / "suite.cc")
            text = (output / "suite.cc").read_text()
            self.assertIn("binding_0.reserve(3)", text)
            self.assertIn("binding_0.emplace_back(values.at(2).value())", text)
            self.assertIn("const auto& binding_1 = values.at(3).value()", text)
            for mutation in ({"list": "yes"}, {"optional": True}):
                spec = contracts.read_contract(contract)
                spec["tensors"][0].update(mutation)
                invalid = output / "bad.json"
                invalid.write_text(json.dumps(spec))
                with self.assertRaisesRegex(ValueError, "unsupported tensor fields"):
                    contracts.read_contract(invalid)
            data = json.loads(suite.read_text())
            data["cases"][0]["inputs"] = data["cases"][0]["inputs"][0]
            invalid = output / "bad-suite.json"
            invalid.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "tensor lists require"):
                suites.generate([contract], [invalid], output / "bad-suite.cc")

    def test_reduced_float_suites_reject_storage_overflow(self):
        suites = module("generate_suites")
        contract = ROOT / "contracts/moe/moe_fused_gate.json"
        suite = ROOT / "suites/moe/moe_fused_gate.json"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            suites.generate([contract], [suite], output / "suite.cc")
            text = (output / "suite.cc").read_text()
            self.assertIn("DataType::kFloat16", text)
            self.assertIn("DataType::kBFloat16", text)
            for dtype, value in (("float16", 65520), ("bfloat16", 3.4e38)):
                data = json.loads(suite.read_text())
                data["cases"][0]["input"]["dtype"] = dtype
                data["cases"][0]["input"]["values"][0] = value
                invalid = output / "bad.json"
                invalid.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, "exceeds finite storage range"):
                    suites.generate([contract], [invalid], output / "bad.cc")

    def test_moe_padding_fixtures_preserve_boolean_storage(self):
        suites = module("generate_suites")
        contract = ROOT / "contracts/moe/topk_softmax.json"
        suite = ROOT / "suites/moe/topk_softmax.json"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            suites.generate([contract], [suite], output / "suite.cc")
            self.assertIn("DataType::kBool", (output / "suite.cc").read_text())
            for value in (-1, 0.5, 2):
                data = json.loads(suite.read_text())
                data["cases"][1]["padding"]["values"][0] = value
                invalid = output / "bad.json"
                invalid.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, "boolean tensor-case values"):
                    suites.generate([contract], [invalid], output / "bad.cc")

    def test_workspace_test_setup_is_explicit_and_validated(self):
        suites = module("generate_suites")
        contract = ROOT / "contracts/quantization/i8_gemm.json"
        suite = ROOT / "suites/quantization/i8_gemm.json"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            suites.generate([contract], [suite], output / "suite.cc")
            text = (output / "suite.cc").read_text()
            self.assertIn("testing::provide_nvidia_test_workspace(ctx);", text)
            self.assertIn("plan.call(ctx", text)
            data = json.loads(suite.read_text())
            data["oracle"]["context_setup"] = "setup(ctx); execute"
            path = output / "invalid.json"
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "invalid public suite component symbol"):
                suites.generate([contract], [path], output / "invalid.cc")

    def test_quantization_suite_has_exact_scales_and_bounded_int8_data(self):
        suites = module("generate_suites")
        contract = ROOT / "contracts/quantization/per_tensor_quant_i8.json"
        suite = ROOT / "suites/quantization/per_tensor_quant_i8.json"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            suites.generate([contract], [suite], output / "suite.cc")
            self.assertIn("DataType::kInt8", (output / "suite.cc").read_text())
            data = json.loads(suite.read_text())
            data["cases"][0]["packed"]["expected"][0] = 128
            invalid = output / "bad.json"
            invalid.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "integer tensor-case value must be exact"):
                suites.generate([contract], [invalid], output / "bad.cc")
            data = json.loads(suite.read_text())
            self.assertTrue(all(case["scale"]["atol"] == 0 for case in data["cases"]))
            data["cases"][0]["scale"]["atol"] = -1
            invalid.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "tensor-case tolerance"):
                suites.generate([contract], [invalid], output / "bad.cc")

    def test_tensor_case_integer_dtype_is_explicit_and_checked(self):
        suites = module("generate_suites")
        contract = ROOT / "contracts/position/separate_table_rope.json"
        suite = ROOT / "suites/position/separate_table_rope.json"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            suites.generate([contract], [suite], output / "suite.cc")
            self.assertIn("DataType::kInt64", (output / "suite.cc").read_text())
            invalid = json.loads(suite.read_text())
            invalid["cases"][0]["positions"]["dtype"] = "int128"
            bad = output / "invalid.json"
            bad.write_text(json.dumps(invalid))
            with self.assertRaisesRegex(ValueError, "unsupported shared tensor-case dtype"):
                suites.generate([contract], [bad], output / "invalid.cc")
            for invalid_value in (0.5, 16777217, 1 << 63):
                data = json.loads(suite.read_text())
                data["cases"][0]["positions"]["values"][0] = invalid_value
                bad.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, "integer tensor-case value must be exact"):
                    suites.generate([contract], [bad], output / "invalid.cc")

    def test_mutable_tensor_suite_requires_goldens_for_every_written_view(self):
        suites = module("generate_suites")
        contract = ROOT / "contracts/normalization/fused_add_rms_norm.json"
        suite = ROOT / "suites/normalization/fused_add_rms_norm.json"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            suites.generate([contract], [suite], output / "suite.cc")
            generated = (output / "suite.cc").read_text()
            self.assertIn("testing::TensorCase", generated)
            self.assertIn("const auto& binding_1 = values.at(1).value();", generated)
            self.assertIn("functional::fused_add_rms_norm", generated)
            data = json.loads(suite.read_text())
            del data["cases"][0]["residual"]["expected"]
            path = output / "bad.json"
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "invalid public suite tensor"):
                suites.generate([contract], [path], output / "bad.cc")

    def test_optional_tensor_metadata_and_public_suite_presence(self):
        compiler = module("generate_contracts")
        suites = module("generate_suites")
        contract = ROOT / "contracts/normalization/layer_norm.json"
        suite = ROOT / "suites/normalization/layer_norm.json"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            compiler.generate(contract, output)
            header = (output / "layer_norm.h").read_text()
            self.assertIn("std::optional<Tensor> bias;", header)
            self.assertIn("has_matching_strides(*tensor)", header)
            self.assertIn("std::optional<TensorMetadata>", header)
            self.assertIn("args.bias.has_value() == std::get<2>(stored).has_value()", header)
            suites.generate([contract], [suite], output / "suite.cc")
            text = (output / "suite.cc").read_text()
            self.assertIn("std::optional<Tensor> bias", text)
            self.assertIn("functional::layer_norm", text)
            bad = compiler.read_contract(contract)
            bad["tensors"][2]["optional"] = 1
            invalid = output / "invalid.json"
            invalid.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "unsupported tensor fields"):
                compiler.read_contract(invalid)

    def test_axis_list_literals_preserve_integer_types_and_bounds(self):
        compiler = module("generate_contracts")
        self.assertEqual(compiler.attribute_literal("std::vector<int64_t>", [1, -2]),
                         "std::vector<int64_t>{1LL, -2LL}")
        self.assertEqual(compiler.attribute_literal("std::optional<std::vector<int64_t>>", []),
                         "std::optional<std::vector<int64_t>>{std::vector<int64_t>{}}")
        for value in ([True], [0.5], [1 << 63], [[1]], "1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                compiler.attribute_literal("std::vector<int64_t>", value)

    def test_representation_equality_is_opt_in_for_float_attributes(self):
        compiler = module("generate_contracts")
        contract = ROOT / "contracts/arithmetic/mul_scalar.json"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            compiler.generate(contract, output)
            text = (output / "mul_scalar.h").read_text()
            self.assertIn("#include <cstring>", text)
            self.assertIn("std::memcmp(&alpha, &rhs.alpha, sizeof(alpha)) == 0", text)
            data = compiler.read_contract(contract)
            data["attributes"][0].update(type="bool", default=False)
            bad = output / "bad.json"
            bad.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "unsupported attribute equality policy"):
                compiler.generate(bad, output)

    def test_optional_and_boolean_attributes_keep_typed_literals(self):
        compiler = module("generate_contracts")
        contract = ROOT / "contracts/indexing/embedding.json"
        self.assertEqual(compiler.attribute_literal("std::optional<int64_t>", -3),
                         "std::optional<int64_t>{-3LL}")
        self.assertEqual(compiler.attribute_literal("std::optional<double>", None),
                         "std::nullopt")
        self.assertEqual(compiler.attribute_literal("bool", False), "false")
        for dtype, value in (("bool", 1), ("std::optional<int64_t>", True),
                             ("int64_t", 1 << 63), ("double", float("nan"))):
            with self.subTest(dtype=dtype, value=value), self.assertRaises(ValueError):
                compiler.attribute_literal(dtype, value)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            compiler.generate(contract, output)
            text = (output / "embedding.h").read_text()
            self.assertIn("std::optional<int64_t> padding_idx = std::nullopt;", text)
            self.assertIn("bool sparse = false;", text)

    def test_versioned_rule_is_generic_and_records_identity(self):
        compiler = module("generate_contracts")
        contract = ROOT / "contracts/normalization/rms_norm.json"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            compiler.generate(contract, output)
            text = (output / "rms_norm.h").read_text()
            self.assertIn("float eps = 1e-06f", text)
            self.assertIn("rules::rms_norm<1>", text)
            self.assertIn("DataType::kFloat64", text)
            self.assertNotIn("Device::Type::kNvidia", text)
            self.assertNotIn("Device::Type::kCpu", text)
            self.assertIn("if (!(true))", text)
            self.assertIn("Tensor weight;", text)
            self.assertIn(
                "const Tensor& input, const Tensor& weight, const Tensor& out", text
            )
            self.assertIn(
                "struct Args { Tensor input; Tensor weight; Tensor out; };", text
            )
            # A second name/function uses the same compiler without central edits.
            spec = compiler.read_contract(contract)
            spec.update(
                id="example.other_norm",
                cpp_name="OtherNorm",
                functional_name="other_norm",
            )
            spec["rule"]["symbol"] = "example::validate_other_norm"
            spec["attributes"].append(
                {"name": "scale", "type": "double", "default": 1.0}
            )
            path = output / "other.json"
            path.write_text(json.dumps(spec))
            compiler.generate(path, output / "second")
            second = (output / "second/other_norm.h").read_text()
            self.assertIn("example::validate_other_norm<1>", second)
            self.assertIn("eps == rhs.eps && scale == rhs.scale", second)
            self.assertIn(
                "const Tensor& input, const Tensor& weight, const Tensor& out", second
            )

    def test_binary_fixture_keeps_the_original_value_signature(self):
        compiler = module("generate_contracts")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            compiler.generate(ROOT / "tests/fixtures/new_operator/mul.json", output)
            text = (output / "example_mul.h").read_text()
            self.assertIn("Tensor input, Tensor other, Tensor out", text)
            self.assertNotIn("const Tensor&", text)

    def test_versioned_rule_references_reject_code_injection_and_invalid_domains(self):
        compiler = module("generate_contracts")
        contract = ROOT / "contracts/normalization/rms_norm.json"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            for transform in (
                lambda s: s["rule"].update(header="../private.h"),
                lambda s: s["rule"].update(header="a.h>\n#error injected"),
                lambda s: s["rule"].update(symbol="example::run(); evil"),
                lambda s: s["rule"].update(version=True),
                lambda s: s["rule"].update(version=0),
                lambda s: s["rule"].update(extra=1),
                lambda s: s.update(dtypes=["float32", "float32"]),
                lambda s: s.update(devices=["invented"]),
                lambda s: s.update(devices=["any", "cpu"]),
                lambda s: s["attributes"][0].update(default=float("inf")),
                lambda s: s["tensors"][0].update(access="invented"),
                lambda s: s["tensors"][0].update(name="ctx"),
                lambda s: s["tensors"][0].update(name="registry"),
                lambda s: s["attributes"][0].update(name="rhs"),
                lambda s: s["attributes"][0].update(name="attrs"),
            ):
                spec = compiler.read_contract(contract)
                transform(spec)
                path.write_text(json.dumps(spec))
                with self.assertRaises(ValueError):
                    compiler.read_contract(path)

    def test_shared_component_uses_declared_domains_and_preserves_installed_metadata(
        self,
    ):
        suites = module("generate_suites")
        contract = ROOT / "contracts/normalization/rms_norm.json"
        public_suite = ROOT / "suites/normalization/rms_norm.json"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            suites.generate(
                [contract], [public_suite], output / "suite.cc", output / "suites"
            )
            text = (output / "suite.cc").read_text()
            self.assertIn("provider_ids<contracts::RmsNorm>(Device::Type::kCpu)", text)
            self.assertNotIn("can_prepare", text)  # No unsupported-provider skip.
            self.assertIn("registry.prepare<contracts::RmsNorm>", text)
            self.assertIn("functional::rms_norm", text)
            installed = json.loads((output / "suites/rms_norm.json").read_text())
            self.assertEqual(installed, json.loads(public_suite.read_text()))
            invalid = json.loads(public_suite.read_text())
            invalid["oracle"]["runner"] = "example::run(); evil"
            path = output / "invalid.json"
            path.write_text(json.dumps(invalid))
            with self.assertRaises(ValueError):
                suites.generate([contract], [path], output / "invalid.cc")
            self.assertFalse((output / "invalid.cc").exists())
            suites.generate(
                [ROOT / "contracts/arithmetic/add.json", contract],
                [ROOT / "suites/arithmetic/add.json", public_suite],
                output / "mixed.cc",
                output / "mixed-suites",
            )
            mixed = (output / "mixed.cc").read_text()
            self.assertIn("testing::run_binary_storage_case", mixed)
            self.assertIn("testing::run_rms_norm_cpu_case", mixed)
            self.assertIn("public_suites=2 cases=9", mixed)
            self.assertEqual(
                json.loads((output / "mixed-suites/rms_norm.json").read_text()),
                json.loads(public_suite.read_text()),
            )

    def test_nvidia_shared_component_reports_cpu_exclusion(self):
        suites = module("generate_suites")
        contract = ROOT / "contracts/movement/copy.json"
        public_suite = ROOT / "suites/movement/copy.json"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            suites.generate(
                [ROOT / "contracts/arithmetic/add.json", contract],
                [ROOT / "suites/arithmetic/add.json", public_suite],
                output / "suite.cc",
                output / "suites",
                nvidia_count_output=output / "nvidia_count.txt",
            )
            text = (output / "suite.cc").read_text()
            self.assertIn("#ifdef INFINIOPS_PUBLIC_SUITE_NVIDIA", text)
            self.assertIn("provider_ids<contracts::Copy>(Device::Type::kNvidia)", text)
            self.assertIn('std::string_view(argv[1]) == "--nvidia"', text)
            copy_case_count = len(json.loads(public_suite.read_text(encoding="utf-8"))["cases"])
            self.assertEqual(int((output / "nvidia_count.txt").read_text()), copy_case_count)
            self.assertIn(f"nvidia_public_suites=1 cases={copy_case_count}", text)
            self.assertIn(f"public_suites=1 cases=5 nvidia_cases_not_run={copy_case_count}", text)
            self.assertEqual(
                json.loads((output / "suites/copy.json").read_text()),
                json.loads(public_suite.read_text()),
            )
            suites.generate(
                [ROOT / "contracts/arithmetic/add.json"],
                [ROOT / "suites/arithmetic/add.json"],
                output / "suite.cc",
                output / "suites",
                nvidia_count_output=output / "nvidia_count.txt",
            )
            self.assertEqual((output / "nvidia_count.txt").read_text(), "0\n")

    def test_zero_attribute_contract(self):
        compiler = module("generate_contracts")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            compiler.generate(ROOT / "tests/fixtures/new_operator/mul.json", output)
            text = (output / "example_mul.h").read_text()
            self.assertIn("example.mul@1:Tensor.Tensor.out", text)
            self.assertNotIn("double alpha", text)
            self.assertIn("functional", text)

    def test_duplicate_fields_unknown_fields_types_and_keywords(self):
        compiler = module("generate_contracts")
        original = compiler.read_contract(ROOT / "contracts/arithmetic/add.json")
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
        add = ROOT / "contracts/arithmetic/add.json"
        mul = ROOT / "tests/fixtures/new_operator/mul.json"
        # The three-file example also works alongside the real arithmetic Mul.
        compiler.load_catalog([*sorted((ROOT / "contracts").rglob("*.json")), mul])
        with self.assertRaises(ValueError):
            compiler.load_catalog([add, add])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "generated"
            collision = root / "name_collision.json"
            collision.write_text(json.dumps(dict(json.loads(mul.read_text()),
                                                functional_name="can_prepare_add")))
            with self.assertRaisesRegex(ValueError, "duplicate generated functional entry point"):
                compiler.load_catalog([add, collision])
            compiler.generate_catalog([add, mul], output, [], root / "catalog.cc")
            unrelated = output / "manual-sentinel.h"
            unrelated.write_text("not owned")
            self.assertTrue((output / "example_mul.h").exists())
            compiler.generate_catalog([add], output, [], root / "catalog.cc")
            self.assertFalse((output / "example_mul.h").exists())
            self.assertFalse((output / "example_mul.contract.json").exists())
            self.assertEqual(unrelated.read_text(), "not owned")
            self.assertNotIn("example_mul.h", (output / "all.h").read_text())

    def test_missing_suite_is_failure(self):
        suites = module("generate_suites")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                suites.generate(
                    [
                        ROOT / "contracts/arithmetic/add.json",
                        ROOT / "tests/fixtures/new_operator/mul.json",
                    ],
                    [ROOT / "suites/arithmetic/add.json"],
                    Path(directory) / "test.cc",
                )
            self.assertFalse((Path(directory) / "test.cc").exists())

    def test_helper_translation_unit_needs_no_anchor(self):
        assembler = module("assemble_providers")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            provider = root / "provider.cc"
            helper = root / "helper.cc"
            provider.write_text("INFINIOPS_IMPLEMENTATION(PRIMARY, Impl)\n")
            helper.write_text("float helper(float x) {return x;}\n")
            assembler.assemble(
                [provider, helper], root / "assembly.cc", root / "count.txt",
                leaves={provider: ("key", "hash", "kCpu")}, leaf_anchors=[(provider, "leaf_example")]
            )
            self.assertEqual((root / "count.txt").read_text(), "1")
            with self.assertRaises(ValueError):
                assembler.assemble([helper], root / "empty.cc")

    def test_single_source_defaults_and_hash(self):
        compiler = module("generate_contracts")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = compiler.read_contract(ROOT / "contracts/arithmetic/add.json")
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
            spec = compiler.read_contract(ROOT / "contracts/arithmetic/add.json")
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
            first.write_text("INFINIOPS_IMPLEMENTATION(GROUP, duplicate)\n")
            second.write_text(first.read_text())
            with self.assertRaises(ValueError):
                assembler.assemble([first, second], root / "out.cc")
            self.assertFalse((root / "out.cc").exists())

    def test_provider_set_and_single_anchor_share_one_assembly(self):
        assembler = module("assemble_providers")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second, helper = (root / name for name in ("set.cc", "one.cc", "helper.cc"))
            first.write_text("INFINIOPS_IMPLEMENTATION(GROUP, native_views)\n")
            second.write_text("INFINIOPS_IMPLEMENTATION(VARIANT, Impl)\n")
            helper.write_text("int helper() { return 1; }\n")
            assembler.assemble([first, second, helper], root / "assembly.cc", root / "count",
                               leaves={second: ("key", "hash", "kCpu")}, leaf_anchors=[(second, "leaf_ordinary")])
            text = (root / "assembly.cc").read_text()
            self.assertEqual(text.count("register_native_views(registry);"), 1)
            self.assertEqual(text.count("register_leaf_ordinary(registry,"), 1)
            self.assertEqual((root / "count").read_text(), "-1")
            second.write_text("INFINIOPS_IMPLEMENTATION(GROUP, native_views)\n")
            with self.assertRaisesRegex(ValueError, "duplicate provider registration anchor"):
                assembler.assemble([first, second], root / "duplicate.cc")
            self.assertFalse((root / "duplicate.cc").exists())
            first.write_text(first.read_text() + "INFINIOPS_IMPLEMENTATION(GROUP, other)\n")
            with self.assertRaisesRegex(ValueError, "one implementation class"):
                assembler.assemble([first], root / "multiple.cc")
            self.assertFalse((root / "multiple.cc").exists())


class SourceAssemblyTests(unittest.TestCase):
    def test_session_cases_require_valid_views_and_rejection_stage(self):
        suites = module("generate_suites")
        spec = {"tensors": [{"name": "x"}, {"name": "y"}]}
        case = {"x": {"values": [2]}, "y": {"values": [2]}, "views": {"y": "x"},
                "expect_reject": "contract"}
        suites.check_case_options(spec, case)
        for changes in ({"views": {"x": "y"}}, {"views": {"y": "z"}},
                        {"y": {"values": [3]}}, {"expect_reject": "provider"}, {"expect_reject": None}):
            with self.assertRaises(ValueError):
                suites.check_case_options(spec, {**case, **changes})

    def test_legacy_tensor_names_do_not_enable_session_options(self):
        suites = module("generate_suites")
        spec = {"cpp_name": "Example", "functional_name": "example", "attributes": [],
                "tensors": [{"name": "views", "access": "read"},
                            {"name": "expect_reject", "access": "write"}]}
        case = {"views": {"shape": [1], "values": [1]},
                "expect_reject": {"shape": [1], "values": [0], "expected": [1]}}
        code = suites.emit_tensor_cases(spec, case, {"device": "cpu", "fixture": "testing::TensorCases"},
                                        runner_mode=True)
        self.assertNotIn("expected prepare rejection", code)
        with self.assertRaisesRegex(ValueError, "conflicts with a tensor name"):
            suites.check_case_options(spec, case)

    def test_primary_precedes_variant_and_missing_anchors_fail(self):
        ap = module("assemble_providers")
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            primary, variant = root / "scalar.cc", root / "blocked.cc"
            output = root / "assembly.cc"
            primary.write_text("INFINIOPS_IMPLEMENTATION(PRIMARY, Impl)")
            variant.write_text("INFINIOPS_IMPLEMENTATION(VARIANT, Impl)")
            leaves = {p: ("key", "hash", "kCpu") for p in (primary, variant)}
            anchors = [(primary, "leaf_scalar"), (variant, "leaf_blocked")]
            ap.assemble([variant, primary], output, leaves=leaves, leaf_anchors=anchors)
            generated = output.read_text()
            self.assertLess(generated.index("register_leaf_scalar(registry"),
                            generated.index("register_leaf_blocked(registry"))
            variant.write_text("// no anchor")
            with self.assertRaisesRegex(ValueError, "source provider"):
                ap.assemble([primary, variant], output, leaves=leaves, leaf_anchors=anchors)


if __name__ == "__main__":
    unittest.main()
