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
            code + "\nINFINIOPS_REGISTER_PROVIDER_SET(sample, install)\n")
        routes = []
        list(catalog.registrations(self.specs, routes))
        return {(d, k) for _, _, _, d, k in routes}

    def test_automatic_package_anchor_uses_real_callback(self):
        unit = self.package / "provider.cc"
        unit.write_text("void install(sdk::Registry &r) { r.add<contracts::B>({}); }\n"
                        "INFINIOPS_REGISTER_PACKAGE(install)\n")
        row, = catalog.registrations(self.specs)
        self.assertEqual((row[1], row[3]), ("sample", ["x/b"]))
        (self.package / "provider-package.cmake").write_text(
            "infiniops_add_provider_package(NAME ${dynamic} ROOT here)\n")
        with self.assertRaisesRegex(ValueError, "literal package NAME"):
            list(catalog.registrations(self.specs))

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

    def test_preserved_entry_requires_automatic_primary(self):
        tree = self.package.parent / "ops"
        source = tree / "x/a/impl_0001.cc"
        source.parent.mkdir(parents=True)
        (tree / "provider-package.cmake").write_text(
            "infiniops_add_implementation_tree(NAME cpu_native DEVICE cpu)")
        (tree / "compat.txt").write_text("x/a/impl_0001.cc\n")
        for macro in ("PROVIDER_SET(cpu_native_a, install)", "IMPL_VARIANT(Impl)"):
            source.write_text("INFINIOPS_REGISTER_" + macro)
            with self.subTest(macro=macro), self.assertRaisesRegex(ValueError, "preserved package anchor"):
                list(catalog.registrations(self.specs))
        source.write_text("INFINIOPS_REGISTER_IMPL_PRIMARY(Impl)")
        entry, = catalog.registrations(self.specs)
        self.assertEqual(entry[1:], ("cpu_native_a", "compat-tree", ["x/a"]))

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
    def test_overloads_composition_and_preserved_tree_names(self):
        root = catalog.ROOT / "contracts"
        specs = {p.relative_to(root).with_suffix("").as_posix(): catalog.contracts.read_contract(p)
                 for p in root.rglob("*.json")}
        sources = list(catalog.registrations(specs))
        by_anchor = {a: names for _, a, _, names in sources}
        providers = catalog.ROOT / "providers"
        if (providers / "metax/extensions/pilot/providers/mul.cc").is_file():
            self.assertEqual(by_anchor["metax_pilot_mul"], ["arithmetic/mul"])
        if (providers / "nvidia/cuda/cat/cat.cu").is_file():
            self.assertEqual(by_anchor["nvidia_cuda_cat"], ["movement/cat"])
        if (providers / "nvidia/flashattention/attention/attention.cc").is_file():
            self.assertIn("attention/flash_attn_varlen_backward", by_anchor["nvidia_flashattention_attention"])
        if (providers / "ascend/aclnn/flash_attn_varlen_func/flash_attn_varlen_func.cc").is_file():
            self.assertIn("attention/flash_attn_varlen_backward", by_anchor["ascend_aclnn_flash_attn_varlen_bsh"])
        self.assertTrue(all(a != "automatic" for _, a, basis, _ in sources if basis == "compat-tree"))


if __name__ == "__main__":
    unittest.main()
