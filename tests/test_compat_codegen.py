import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "generate_compat", ROOT / "tools/generate_compat.py"
)
compiler = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compiler)


class CompatibilityGenerationTests(unittest.TestCase):
    def test_optional_list_and_defaults_preserve_formal_types(self):
        signatures = compiler.signatures("""
          void operator()(const std::optional<std::vector<int64_t>> dims,
                          const std::optional<Tensor> input, bool flag = false,
                          Tensor out) const;
        """)
        self.assertEqual(
            [a["type"] for a in signatures[0]],
            [
                "std::optional<std::vector<int64_t>>",
                "std::optional<Tensor>",
                "bool",
                "Tensor",
            ],
        )
        self.assertEqual(signatures[0][2]["default"], "false")

    def test_unknown_type_and_missing_signatures_fail(self):
        for text in ("class Empty {};", "void operator()(std::any mystery) const;"):
            with self.assertRaises(ValueError):
                compiler.signatures(text)
        with self.assertRaisesRegex(ValueError, "non-void"):
            compiler.signatures("""
              virtual void operator()(Tensor input, Tensor out) const;
              virtual Tensor operator()(Tensor input) const;
            """)

    def test_cache_removal_preserves_typed_configuration(self):
        text = """class TypedConfig { int value; };
        template<> struct CacheKeyBuilder<Foo> {
          int operator()() { if (true) { return 4; } return 5; }
        };
        class Foo {};"""
        cleaned = compiler.strip_cache_builders(text)
        self.assertIn("class TypedConfig", cleaned)
        self.assertIn("class Foo", cleaned)
        self.assertNotIn("CacheKeyBuilder", cleaned)

    def test_fixed_53_generate_once_without_legacy_dispatch(self):
        source = ROOT / "compatibility/infiniops-1ca4777"
        entries = json.loads(
            (ROOT / "verification/baseline/lm-inventory.json").read_text()
        )["profile"]["entries"]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "include"
            catalog = compiler.generate(source, entries, output)
            generated = (output / "infini/ops/compat/generated.h").read_text()
            self.assertIn("configuration_snapshot(const Config& config)", generated)
            self.assertIn("typeid(config) == typeid(GemmConfig)", generated)
            self.assertIn("std::make_shared<const GemmConfig>", generated)
            self.assertIn("legacy_configuration_key(const Config& config)", generated)
            self.assertIn("GemmConfig::PrecisionFrom(config)", generated)
            self.assertIn("FlashAttnWithKvcacheConfig::BoundFrom(config)", generated)
            self.assertIn(
                "legacy_config_float(TopkSoftmaxConfig::SoftcapFrom(config))", generated
            )
            self.assertIn("append_legacy_argument_key<MulOverload1>", generated)
            self.assertIn(
                "append_legacy_argument_key<RowL2NormalizeOverload0>", generated
            )
            self.assertEqual(len({c["class_name"] for c in catalog}), 53)
            self.assertEqual(len(catalog), 63)
            self.assertEqual(len({c["key"] for c in catalog}), 63)
            # The optimization changes bridge borrowing, not the pinned public
            # contract identity. This digest was recorded before the change.
            identities = sorted((c["key"], c["hash"]) for c in catalog)
            self.assertEqual(
                hashlib.sha256(
                    json.dumps(identities, separators=(",", ":")).encode()
                ).hexdigest(),
                "6bbb7c756631fa001c0858d286cfe3c0a017ad342aa4d2b4e41df538d645e5a2",
            )
            self.assertFalse((output / "infini/ops/compat/enabled.h").exists())
            for path in output.rglob("*.h"):
                content = path.read_text()
                self.assertNotIn("CacheKeyBuilder<", content)
                self.assertNotIn("SelectWithDevice", content)
                self.assertNotIn("TuningManager", content)
            sampling = next(
                c for c in catalog if c["class_name"] == "TopKTopPSamplingFromLogits"
            )
            self.assertEqual(sampling["dynamic_arguments"], [7, 8])
            generated = (output / "infini/ops/compat/generated.h").read_text()
            self.assertIn("#include <variant>", generated)
            self.assertIn("#include <utility>", generated)
            self.assertEqual(generated.count("template<> struct ExecutionFamily<"), 53)
            self.assertNotIn("compat::make<", generated)
            self.assertNotIn("compat::can<", generated)
            self.assertNotIn("compat::call<", generated)
            self.assertNotIn("compat::invoke<", generated)
            self.assertIn("add_overload<Copy, Concrete, CopyOverload0>", generated)
            self.assertIn("std::index_sequence<7, 8>", generated)
            self.assertEqual(generated.count("static std::size_t cache_epoch()"), 63)
            self.assertNotIn("auto normalized = args", generated)
            self.assertNotIn("std::get<7>(normalized)", generated)
            self.assertNotIn("std::get<8>(normalized)", generated)
            sources = sorted((output.parent / "src").glob("compat_*.cc"))
            self.assertEqual(len(sources), 53)
            cmake = (output.parent / "sources.cmake").read_text()
            self.assertIn("INFINIOPS_LM_COMPAT_BRIDGE_SOURCES", cmake)
            self.assertEqual(cmake.count("${CMAKE_CURRENT_LIST_DIR}/src/"), 53)
            for entry in entries:
                cls = entry["class_name"]
                path = output.parent / "src" / f"compat_{entry['operator']}.cc"
                content = path.read_text()
                self.assertIn(f"/src/{path.name}", cmake)
                self.assertIn("#include <infini/ops/compat/generated.h>", content)
                # Per-Key storage is exported and owned by exactly one bridge;
                # public clear_cache must reach the library's cache epoch.
                declaration = (
                    "template<> INFINIOPS_API std::atomic<std::size_t> "
                    f"CacheEpoch<{cls}>::value;"
                )
                definition = declaration[:-1] + "{0};"
                self.assertEqual(generated.count(declaration), 1)
                self.assertEqual(content.count(definition), 1)
                self.assertIn(
                    f"Binding<{cls}>::indices(const Device::Type& device)", content
                )
                self.assertIn(
                    f"Binding<{cls}>::default_config(const Device::Type& device)",
                    content,
                )
                default_body = content.split(
                    f"Config Binding<{cls}>::default_config(const Device::Type& device) {{",
                    1,
                )[1].split("\n}", 1)[0]
                disabled = (
                    "if (!compat::device_enabled(device)) throw "
                    'std::invalid_argument("operator device is not enabled");'
                )
                inactive = (
                    "if (values.empty()) throw std::invalid_argument("
                    '"operator has no active implementation for this device");'
                )
                self.assertIn(disabled, default_body)
                self.assertIn(inactive, default_body)
                self.assertNotIn("no active legacy provider", default_body)
                # Automatic defaults still require an enabled device and at
                # least one active implementation, just as the fixed SDK did.
                self.assertLess(
                    default_body.index(disabled),
                    default_body.index("auto values = indices(device);"),
                )
                self.assertLess(
                    default_body.index("auto values = indices(device);"),
                    default_body.index(inactive),
                )
                self.assertLess(
                    default_body.index(inactive),
                    default_body.index("return Config::Automatic();"),
                )
                header = generated.split(f"template<> struct Binding<{cls}> {{", 1)[
                    1
                ].split("\n};", 1)[0]
                overloads = [c for c in catalog if c["class_name"] == cls]
                family = generated.split(
                    f"template<> struct ExecutionFamily<{cls}> {{", 1
                )[1].split("\n};", 1)[0]
                alternatives = ", ".join(
                    f"{cls}Overload{index}::Args" for index in range(len(overloads))
                )
                self.assertIn(f"using Args = std::variant<{alternatives}>;", family)
                self.assertIn(
                    "using InvocationState = compat::InvocationState;", family
                )
                self.assertIn(
                    "using ConfigurationUpdate = std::unique_ptr<Config>;", family
                )
                self.assertIn(
                    "inline static constexpr std::size_t protocol_version = 1;",
                    family,
                )
                self.assertIn(
                    "static decltype(auto) visit(const Args& args, Visitor&& visitor)",
                    family,
                )
                self.assertEqual(
                    re.findall(r"case (\d+):", family),
                    [str(index) for index in range(len(overloads))],
                )
                self.assertIn("default: throw std::bad_variant_access();", family)
                for index, overload in enumerate(overloads):
                    contract = f"{cls}Overload{index}"
                    declaration = generated.split(f"struct {contract} :", 1)[1].split(
                        "\n};", 1
                    )[0]
                    self.assertIn(f"using OperatorKey = {cls};", declaration)
                    self.assertIn(
                        f"using ExecutionFamily = compat::ExecutionFamily<{cls}>;",
                        declaration,
                    )
                    self.assertIn(
                        f"inline static constexpr std::size_t overload_index = {index};",
                        declaration,
                    )
                    self.assertIn(
                        f"case {index}: return std::forward<Visitor>(visitor)("
                        f"ContractTag<{contract}>{{}}, std::get<{index}>(args));",
                        family,
                    )
                    # The catalog describes a prepared-instance invocation
                    # protocol. Only a separately verified provider manifest
                    # can qualify a native provider for this protocol.
                    self.assertEqual(
                        overload["execution_family"],
                        {
                            "cpp_type": f"compat::ExecutionFamily<{cls}>",
                            "protocol_version": 1,
                            "invocation_state_cpp_type": "compat::InvocationState",
                            "invocation_state_protocol_version": 1,
                            "configuration_update_protocol_version": 1,
                            "configuration_cache_projection": "pinned_legacy_key",
                            "overload_index": index,
                            "qualification_source": "provider_source_manifest",
                            "requires_pinned_qualification": True,
                            "qualification_granted": False,
                        },
                    )
                self.assertEqual(
                    generated.count(
                        f"return CacheEpoch<{cls}>::value.load(std::memory_order_relaxed);"
                    ),
                    len(overloads),
                )
                self.assertEqual(
                    header.count("static INFINIOPS_API"), len(overloads) * 6 + 2
                )
                for method in (
                    "make",
                    "can",
                    "call",
                    "invoke",
                    "make_default",
                    "call_default",
                ):
                    declarations = re.findall(
                        rf"static INFINIOPS_API [^\n]+ {method}\(([^\n]+)\);", header
                    )
                    definitions = re.findall(
                        rf"Binding<{cls}>::{method}\(([^\n]+)\) \{{", content
                    )
                    self.assertEqual(len(declarations), len(overloads), (cls, method))
                    self.assertEqual(len(definitions), len(overloads), (cls, method))
                    for declared, defined, overload in zip(
                        declarations, definitions, overloads
                    ):
                        declared_without_defaults = ", ".join(
                            p.partition("=")[0].strip()
                            for p in compiler.split_parameters(declared)
                        )
                        self.assertEqual(
                            declared_without_defaults, defined, (cls, method)
                        )
                        self.assertNotIn(" = ", defined)
                        params = compiler.split_parameters(defined)
                        # Config/Handle/Operator prefixes and every formal
                        # argument borrow const objects for synchronous submit.
                        for param in params:
                            self.assertTrue(param.startswith("const "), param)
                            self.assertIn("& ", param)
                        formal = overload["arguments"]
                        self.assertEqual(
                            params[-len(formal) :],
                            [f"const {a['type']}& {a['name']}" for a in formal],
                        )
            self.assertIn(
                "compat::make<Copy, CopyOverload0>",
                (output.parent / "src/compat_copy.cc").read_text(),
            )

    def test_generated_bridge_incremental_stability_and_owned_cleanup(self):
        source = ROOT / "compatibility/infiniops-1ca4777"
        entries = json.loads(
            (ROOT / "verification/baseline/lm-inventory.json").read_text()
        )["profile"]["entries"]
        entries = [
            entry for entry in entries if entry["class_name"] in ("Copy", "Fill")
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "include"
            compiler.generate(source, entries, output)
            paths = [path for path in root.rglob("*") if path.is_file()]
            for path in paths:
                os.utime(path, ns=(1000000000, 1000000000))
            before = {
                path: (path.stat().st_mtime_ns, path.read_bytes()) for path in paths
            }
            compiler.generate(source, entries, output)
            self.assertEqual(
                before,
                {path: (path.stat().st_mtime_ns, path.read_bytes()) for path in paths},
            )
            sentinel = root / "src/compat_user_owned.cc"
            sentinel.write_text("// Not owned by the generator.\n")
            copy = [entry for entry in entries if entry["class_name"] == "Copy"]
            compiler.generate(source, copy, output)
            self.assertTrue((root / "src/compat_copy.cc").exists())
            self.assertFalse((root / "src/compat_fill.cc").exists())
            self.assertTrue(sentinel.exists())
            self.assertNotIn("compat_fill.cc", (root / "sources.cmake").read_text())


if __name__ == "__main__":
    unittest.main()
