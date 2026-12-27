"""Source catalog checks. No vendor SDK or configured build is required."""
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_operator_catalog as catalog


class AuthoredCoverageTests(unittest.TestCase):
    spec = {"attributes": [{"name": "alpha", "default": 1}],
            "tensors": [{"name": "x", "access": "read"}, {"name": "out", "access": "write"}]}
    first = {"name": "first", "attributes": {}, "x": {"shape": [1], "values": [2]},
             "out": {"shape": [1], "values": [0], "expected": [2]}}
    reject = {"name": "bad", "expect_reject": "contract"}

    def check(self, second, *, mandatory=True):
        suite = {"cases": [self.first], "session_cases": [second]}
        suite.setdefault("shared_cases" if mandatory else "session_cases", []).append(self.reject)
        catalog.check_authored_coverage("x", self.spec, suite)

    def test_session_positive_and_mandatory_rejection(self):
        self.check(dict(self.first, name="second", x={"shape": [1], "values": [3]}))

    def test_optional_rejection_does_not_count(self):
        with self.assertRaisesRegex(ValueError, "mandatory contract rejection"):
            self.check(dict(self.first, attributes={"alpha": 2}), mandatory=False)

    def test_renamed_or_relaxed_golden_is_not_an_input(self):
        with self.assertRaisesRegex(ValueError, "distinct authored"):
            self.check(dict(self.first, name="another", out=dict(self.first["out"], expected=[3], atol=1)))

    def test_equivalent_layout_storage_defaults_and_output_poison_do_not_count(self):
        equivalent = dict(self.first["x"], strides=[1], dtype="float32",
                          values={"count": 1, "fill": 2, "updates": []})
        with self.assertRaisesRegex(ValueError, "distinct authored"):
            self.check(dict(self.first, name="alias", x=equivalent, attributes={"alpha": 1},
                            out=dict(self.first["out"], values=[-1])))

    def test_inplace_values_and_list_layout_are_inputs(self):
        tensor = self.first["out"]
        self.assertNotEqual(catalog._fixture_input(tensor, "readwrite"),
                            catalog._fixture_input(dict(tensor, values=[-1]), "readwrite"))
        self.assertNotEqual(catalog._fixture_input([tensor], "write"),
                            catalog._fixture_input([dict(tensor, strides=[2])], "write"))


class DtypeFixtureTests(unittest.TestCase):
    spec = {"dtypes": ["int32", "bool"],
            "tensors": [{"name": "ids", "list": True}, {"name": "mask"}]}

    def test_rejection_does_not_count_as_positive_coverage(self):
        suite = {"cases": [{"ids": [{"dtype": "int32"}], "mask": None}],
                 "shared_cases": [{"mask": {"dtype": "bool"}, "expect_reject": "contract"}]}
        with self.assertRaisesRegex(ValueError, "bool"):
            catalog.check_dtype_fixtures("sample", self.spec, suite)

    def test_list_and_optional_tensor_coverage(self):
        suite = {"cases": [{"ids": [{"dtype": "int32"}], "mask": None}],
                 "shared_cases": [{"ids": [], "mask": {"dtype": "bool"}}]}
        catalog.check_dtype_fixtures("sample", self.spec, suite)

    def test_derived_probe_counts_towards_source_coverage(self):
        suite = {"cases": [{"ids": [{"dtype": "int32"}], "mask": None}]}
        probe = {"ids": [], "mask": {"dtype": "bool"}}
        with patch.object(catalog.dtype_variants, "additional_cases", return_value=[probe]):
            catalog.check_dtype_fixtures("sample", self.spec, suite)


class FamilyLayoutTests(unittest.TestCase):
    def test_architecture_and_fusion_use_existing_families(self):
        catalog.check_family_layout([
            "moe/routed_swiglu_moe", "sequence/selective_scan",
            "normalization/qk_rms_rope_backward", "normalization/qk_rms_rope",
            "activation/threshold_backward",
        ])

    def test_nonsemantic_and_nested_directories_are_rejected(self):
        for path in ("fused/x", "models/x", "sequence/models/x", "x", "nvidia/x"):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "semantic family"):
                catalog.check_family_layout([path])

    def test_duplicate_owners_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "multiple public families"):
            catalog.check_family_layout(["sequence/mix", "activation/mix"])

    def test_backward_stays_with_forward_in_either_source_order(self):
        for paths in (["spatial/x", "activation/x_backward"],
                      ["activation/x_backward", "spatial/x"]):
            with self.assertRaisesRegex(ValueError, "keep x_backward with x in spatial"):
                catalog.check_family_layout(paths)


class RegistrationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        override = patch.object(catalog, "ROOT", self.root)
        override.start()
        self.addCleanup(override.stop)
        self.package = self.root / "providers/cpu/native/sample"
        self.package.mkdir(parents=True)
        (self.package / "provider-package.cmake").write_text(
            "infiniops_add_provider_package(NAME sample REQUIRES_CONTRACTS x/a x/b)\n")
        self.specs = {
            "x/" + n.lower(): {"cpp_name": n, "id": "infini.test", "version": 1, "overload": n}
            for n in ("A", "B")
        }

    def scan(self, code):
        (self.package / "provider.cc").write_text(
            code.replace("void install(", "void sample::publish(") + "\nINFINIOPS_IMPLEMENTATION(GROUP, sample)\n")
        routes = []
        list(catalog.registrations(self.specs, routes))
        return {(d, k) for _, _, _, d, k in routes}

    def test_group_uses_declared_type_and_real_publish_function(self):
        unit = self.package / "provider.cc"
        unit.write_text("void unused::publish(sdk::Registry &r) { r.add<contracts::A>({}); }\n"
                        "void selected::publish(sdk::Registry &r) { r.add<contracts::B>({}); }\n"
                        "INFINIOPS_IMPLEMENTATION(GROUP, selected)\n")
        row, = catalog.registrations(self.specs)
        self.assertEqual((row[1], row[3]), ("selected", ["x/b"]))

    def test_typed_group_follows_inherited_contract(self):
        self.assertEqual(self.scan("""
            struct Unused : Kernel<contracts::A> {};
            struct Active : Kernel<contracts::B> {};
            template<class Impl> void bind(sdk::Registry &r) {
                using Op = typename Impl::Contract;
                r.add<Op>({});
            }
            void install(sdk::Registry &r) { bind<Active>(r); }
        """), {("cpu", "x/b")})

    def test_shared_package_does_not_claim_a_specific_device(self):
        self.package = self.root / "providers/common/backend/kernels"
        self.package.mkdir(parents=True)
        (self.package / "provider-package.cmake").write_text(
            "infiniops_add_provider_package(NAME kernels REQUIRES_CONTRACTS x/a)\n")
        self.assertEqual(self.scan("""
            void install(sdk::Registry &r) { r.add<contracts::A>({}); }
        """), {("common", "x/a")})

    def test_dependencies_and_unused_registrars(self):
        self.assertEqual(self.scan("""
            void unused(sdk::Registry &r) { r.add<contracts::B>({}); }
            void install(sdk::Registry &r) {
                // r.add<contracts::B>({});
                r.add_composed<contracts::A>({});
                #if 0
                #ifdef SOME_OPTION
                r.add<contracts::B>({});
                #endif
                #endif
                #if 1
                r.can_prepare<contracts::B>();
                #else
                r.add<contracts::B>({});
                #endif
                r.set_default<contracts::B>();
            }
        """), {("cpu", "x/a")})

    def test_shared_template_and_conditional_sibling(self):
        (self.package / "shared.h").write_text("""
            using Op = contracts::A;
            template<class Backend> void bind(sdk::Registry &r) { r.add<Op>({}); }
        """)
        (self.package / "extra.cc").write_text("""
            using Op = contracts::B;
            void extra(sdk::Registry &r) { r.add<Op>({}); }
        """)
        self.assertEqual(self.scan("""
            #include "shared.h"
            void install(sdk::Registry &x) {
                bind<Backend>(x);
                #ifdef OPTIONAL_PROVIDER
                extra(x);
                #endif
            }
        """), {("cpu", "x/a"), ("cpu", "x/b")})

    def test_device_specific_instantiations(self):
        self.assertEqual(self.scan("""
            template<Device::Type D> void route(sdk::Registry &r) {
                r.add<contracts::B>({id, hash, supports, prepare, D});
            }
            void install(sdk::Registry &r) {
                route<Device::Type::kCpu>(r);
                route<Device::Type::kNvidia>(r);
            }
        """), {("cpu", "x/b"), ("nvidia", "x/b")})

    def test_direct_device_is_per_binding(self):
        self.assertEqual(self.scan("""
            void install(sdk::Registry &r) {
                r.add<contracts::A>({id, hash, supports, prepare, Device::Type::kNvidia});
                r.add<contracts::B>({id, hash, [] { return Device::Type::kNvidia; },
                                     prepare, Device::Type::kCpu});
            }
        """), {("nvidia", "x/a"), ("cpu", "x/b")})
        with self.assertRaisesRegex(ValueError, "ambiguous registration device"):
            self.scan("""
                void install(sdk::Registry &r) {
                    r.add<contracts::A>({id, hash, supports, prepare,
                        flag ? Device::Type::kNvidia : Device::Type::kCpu});
                }
            """)

    def test_template_argument_must_match_registered_alias(self):
        with self.assertRaisesRegex(ValueError, "conflicting typed registrar"):
            self.scan("""
                using Other = contracts::B;
                template<class T> void bind(sdk::Registry &r) { r.add<Other>({}); }
                void install(sdk::Registry &r) { bind<contracts::A>(r); }
            """)

    def test_tree_source_role_does_not_change_contract_identity(self):
        tree = self.package.parent / "ops"
        source = tree / "x/a/strided.cc"
        source.parent.mkdir(parents=True)
        (tree / "provider-package.cmake").write_text(
            "infiniops_add_implementation_tree(NAME cpu_native DEVICE cpu)")
        for role in ("PRIMARY", "VARIANT", "DOMAIN", "CANDIDATE"):
            source.write_text(f"INFINIOPS_IMPLEMENTATION({role}, Impl)")
            with self.subTest(role=role):
                entry, = catalog.registrations(self.specs)
                self.assertEqual(entry[3], ["x/a"])

    def test_no_inference_from_required_contracts_or_partial_registration(self):
        for code in ["", "r.add<contracts::A>({}); unknown(r);", "r.add<Missing>({});",
                     "r.add<contracts::A>({}); unknown<contracts::B>(r);"]:
            with self.subTest(code=code), self.assertRaisesRegex(ValueError, "cannot resolve registrations"):
                self.scan("void install(sdk::Registry &r) {" + code + "}")

    def test_ambiguous_template_arguments(self):
        with self.assertRaisesRegex(ValueError, "ambiguous template arguments"):
            self.scan("""
                template<class X, class Y> void add(sdk::Registry &r) { r.add<X>({}); }
                void install(sdk::Registry &r) { add<contracts::A, contracts::B>(r); }
            """)


class StableReleaseTests(unittest.TestCase):
    def test_dtype_correction_is_a_strict_ordered_subset(self):
        path = Path("contracts/demo/example.json")
        old = {"id": "demo.example", "dtypes": ["float16", "bfloat16", "int32"],
               "semantics": "Packed words."}
        new = dict(old, dtypes=["float16", "int32"])
        change = {"path": path.as_posix(), "target": path.as_posix(),
                  "before": [catalog.surface_digest(old)], "after": catalog.surface_digest(new),
                  "removed_dtypes": ["bfloat16"]}
        catalog.check_dtype_correction(path, old, new, change)
        for altered in (dict(new, id="demo.changed"), dict(new, semantics="Other."),
                        dict(new, dtypes=["int32", "float16"]), dict(new, dtypes=["int32"]),
                        dict(new, dtypes=["float16", "int32", "float32"]), old):
            with self.subTest(altered=altered), self.assertRaisesRegex(ValueError, "dtype-only"):
                catalog.check_dtype_correction(path, old, altered,
                                              dict(change, after=catalog.surface_digest(altered)))
        for edit in ({"target": "contracts/other/example.json"}, {"path": "other.json"},
                     {"tensors": {}}, {"before": []}, {"after": "0" * 64},
                     {"removed_dtypes": []}, {"removed_dtypes": ["unknown"]},
                     {"removed_dtypes": ["bfloat16", "bfloat16"]},
                     {"removed_dtypes": old["dtypes"]}):
            with self.subTest(edit=edit), self.assertRaisesRegex(ValueError, "dtype"):
                catalog.check_dtype_correction(path, old, new, dict(change, **edit))

    def test_corrected_baseline_requires_the_pinned_target(self):
        path = Path("contracts/demo/example.json")
        source = {"dtypes": ["float32", "int32"], "semantics": "Packed words."}
        target = dict(source, dtypes=["int32"])
        change = {"path": path.as_posix(), "target": path.as_posix(),
                  "removed_dtypes": ["float32"], "before": [catalog.surface_digest(source)],
                  "after": catalog.surface_digest(target)}
        catalog.check_dtype_correction(path, target, target, change)
        other = dict(target, semantics="Other.")
        for archived, current in ((target, source), (target, other), (other, other)):
            with self.subTest(archived=archived, current=current), self.assertRaisesRegex(ValueError, "dtype"):
                catalog.check_dtype_correction(path, archived, current, change)
        for edit in ({"before": []}, {"before": [change["after"]]}, {"after": "0" * 64},
                     {"path": "other.json"}, {"target": "other.json"},
                     {"removed_dtypes": ["unknown"]}, {"removed_dtypes": ["int32"]}):
            with self.subTest(edit=edit), self.assertRaisesRegex(ValueError, "dtype"):
                catalog.check_dtype_correction(path, target, target, dict(change, **edit))

    def test_dtype_correction_preserves_release_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "contracts/demo/example.json"
            suite = root / "suites/demo/example.json"
            spec = {"id": "demo.example", "version": 1, "elementwise": "unary",
                    "dtypes": ["float32", "int32"], "semantics": "Identity.", "limits": "Dense."}
            old = catalog.contracts.expand_rule(spec)
            key = catalog.contracts.contract_key(old)
            cases = {"contract": key, "cases": [{"name": "first"}]}
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w") as archive:
                for file, data in ((path, spec), (suite, cases)):
                    file.parent.mkdir(parents=True)
                    file.write_text(json.dumps(data))
                    archive.add(file, arcname=file.relative_to(root))

            location = path.relative_to(root).as_posix()
            path.write_text(json.dumps(dict(spec, dtypes=["int32"])))
            correction = {"path": location, "target": location, "removed_dtypes": ["float32"],
                          "before": [catalog.surface_digest(old)],
                          "after": catalog.surface_digest(catalog.contracts.read_contract(path))}
            digest = catalog.surface_digest({location: old})

            def compare(change, baseline=digest):
                return catalog.compare_release("0" * 40, stable_digest=baseline, migrations={key: change})

            corrected = io.BytesIO()
            with tarfile.open(fileobj=corrected, mode="w") as archive:
                for file in (path, suite):
                    archive.add(file, arcname=file.relative_to(root))
            corrected_digest = catalog.surface_digest({location: catalog.contracts.read_contract(path)})

            with patch.object(catalog, "ROOT", root), \
                    patch.object(catalog.subprocess, "check_output", return_value=buf.getvalue()):
                self.assertEqual(compare(correction), 2)
                with patch.object(catalog.subprocess, "check_output", return_value=corrected.getvalue()):
                    self.assertEqual(compare(correction, corrected_digest), 2)
                    with self.assertRaisesRegex(ValueError, "stable declaration expansion"):
                        compare(correction, digest)
                    suite.write_text(json.dumps(dict(cases, cases=[])))
                    with self.assertRaisesRegex(ValueError, "released case"):
                        compare(correction, corrected_digest)
                    suite.write_text(json.dumps(cases))
                self.assertEqual(compare(correction), 2)
                with self.assertRaisesRegex(ValueError, "invalid source migration"):
                    compare({k: v for k, v in correction.items() if k != "removed_dtypes"})
                suite.write_text(json.dumps(dict(cases, contract="changed")))
                with self.assertRaisesRegex(ValueError, "released suite binding"):
                    compare(correction)
                suite.write_text(json.dumps(dict(cases, cases=[])))
                with self.assertRaisesRegex(ValueError, "released case"):
                    compare(correction)
                path.rename(path.with_name("moved.json"))
                with self.assertRaisesRegex(ValueError, "identity or path"):
                    compare(correction)

    def test_migration_preserves_values_and_rejects_collisions(self):
        original = {"shape": [1], "values": [7], "expected": [7]}
        case = {"name": "old", "x": original, "attributes": {"level": 2}, "atol": 0.0}
        suite = {"session_cases": [case]}
        change = {"tensors": {"x": "source"}, "attributes": {"level": "scale"},
                  "constants": {"capacity": 5}}
        catalog.migrate_fixture(suite, change)
        self.assertEqual(suite["session_cases"], [
            {"name": "old", "source": original, "attributes": {"scale": 2, "capacity": 5},
             "atol": 0.0}])
        with self.assertRaisesRegex(ValueError, "collides"):
            catalog.migrate_fixture({"cases": [dict(case, source={})]}, change)
        with self.assertRaisesRegex(ValueError, "conflicts"):
            catalog.migrate_fixture(suite, change)

    def test_stable_public_names_cases_and_legacy_dispatch(self):
        # Model an immutable release without requiring .git or a Legacy build.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        contract = root / "contracts/demo/example.json"
        suite = root / "suites/demo/example.json"
        dispatch = root / "legacy/lm/legacy-dispatch.json"
        spec = {"id": "demo.example", "version": 1, "elementwise": "unary",
                "dtypes": ["float32"], "semantics": "Identity.", "limits": "Dense.",
                "published_names": {"cpp_name": "OldName", "functional_name": "old_name"}}
        cases = {"contract": catalog.contracts.contract_key(catalog.contracts.expand_rule(spec)),
                 "cases": [{"name": "first"}, {"name": "added"}]}
        original = {contract: spec, suite: cases, dispatch: {"Example": ["Tensor"]}}
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as archive:
            for path, value in original.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(value))
                archive.add(path, arcname=path.relative_to(root))

        digest = catalog.surface_digest({
            contract.relative_to(root).as_posix(): catalog.contracts.expand_rule(spec),
        })

        def compare(path, replacement):
            path.write_text(json.dumps(replacement))
            try:
                with patch.object(catalog, "ROOT", root), \
                        patch.object(catalog.subprocess, "check_output", return_value=buf.getvalue()):
                    return catalog.compare_release("0" * 40, stable_digest=digest)
            finally:
                path.write_text(json.dumps(original[path]))

        extra = dict(cases, cases=[*cases["cases"], {"name": "extra"}])
        self.assertEqual(compare(suite, extra), 3)
        defaults = catalog.contracts._signature_defaults
        with patch.object(catalog.contracts, "_signature_defaults",
                          lambda s: dict(defaults(s), cpp_name="ChangedDefault")):
            with self.assertRaisesRegex(ValueError, "stable declaration expansion"):
                compare(suite, extra)
        for path, value, error in (
            (suite, dict(cases, cases=cases["cases"][:1]), "released case"),
            (contract, dict(spec, cpp_name="OtherName"), "released contract"),
            (dispatch, {}, "legacy dispatch"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                compare(path, value)


class SourceDistributionTests(unittest.TestCase):
    def test_overloads_composition_and_tree_names(self):
        root = catalog.ROOT / "contracts"
        specs = {p.relative_to(root).with_suffix("").as_posix(): catalog.contracts.read_contract(p)
                 for p in root.rglob("*.json")}
        sources = list(catalog.registrations(specs))
        by_anchor = {a: names for _, a, _, names in sources}
        providers = catalog.ROOT / "providers"
        self.assertNotIn("metax_pilot_mul", by_anchor)
        for path in providers.rglob("*"):
            if path.suffix in {".h", ".hpp", ".cc", ".cu", ".cpp", ".cxx", ".cuh"}:
                self.assertNotIn("infini/ops/compat/", path.read_text(encoding="utf-8"), str(path))
        if (providers / "nvidia/cuda/cat/cat.cu").is_file():
            self.assertEqual(by_anchor["nvidia_cuda_cat"], ["movement/cat"])
        if (providers / "nvidia/flashattention/attention/attention.cc").is_file():
            self.assertIn("attention/flash_attn_varlen_backward", by_anchor["nvidia_flashattention_attention"])
        if (providers / "ascend/aclnn/flash_attn_varlen_func/flash_attn_varlen_func.cc").is_file():
            self.assertIn("attention/flash_attn_varlen_backward", by_anchor["ascend_aclnn_flash_attn_varlen_bsh"])
        self.assertFalse(any(basis == "compat-tree" for _, _, basis, _ in sources))


if __name__ == "__main__":
    unittest.main()
