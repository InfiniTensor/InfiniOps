import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import tempfile
import sys
import unittest
import copy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
from fixed_inputs import fixed_inputs
spec = importlib.util.spec_from_file_location(
    "generate_compat", ROOT / "legacy/tools/generate_compat.py"
)
compiler = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compiler)


def mapped_entries():
    return compiler.mapped_entries(
        ROOT / "legacy/frozen/infiniops-1ca4777", fixed_inputs() / "source-manifest.json",
        sorted((ROOT / "legacy/lm/mappings").rglob("*.json")))


class CompatibilityGenerationTests(unittest.TestCase):
    def test_short_adapters_preserve_wire_catalog_and_explicit_names(self):
        source = ROOT / "legacy/frozen/infiniops-1ca4777"
        entries = mapped_entries()
        contracts = sorted((ROOT / "contracts").rglob("*.json"))
        maps = sorted((ROOT / "legacy/lm/mappings").glob("*.json"))
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            expanded = []
            for path in maps:
                full = folder / path.name
                value = json.loads(path.read_bytes())
                wire = compiler.wire_mapping(value)
                self.assertEqual(compiler.wire_mapping(wire), wire)
                full.write_text(json.dumps(wire))
                expanded.append(full)

            def emit(name, files):
                out = folder / name
                catalog = compiler.generate(source, entries, out / "include",
                                            contract_catalog=contracts, compatibility_maps=files)
                return catalog, "\n".join(p.read_text() for p in (out / "src").glob("*.cc"))

            current, private = emit("short", maps)
            previous, literal = emit("explicit", expanded)
            self.assertEqual(current, previous)
            self.assertNotRegex(private, r"native_qualification::\w+_v\d+\(")
            self.assertIn("native_qualification::add(", private)
            self.assertIn("native_qualification::add_v2(", literal)
            self.assertIn("native_qualification::gelu_legacy_mode(", private)
            self.assertIn("native_qualification::gelu_legacy_mode(", literal)

    def test_typed_facade_uses_normalized_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            compact = folder / "compact.json"
            compact.write_text(json.dumps({
                "id": "example.square", "version": 1, "elementwise": "unary",
                "dtypes": ["float32"], "semantics": "Square", "limits": "Disjoint",
            }))
            full = folder / "full.json"
            _, (spec,) = compiler._read_mapping_inputs([], [compact])
            full.write_text(json.dumps(spec))
            facade = folder / "square.json"
            facade.write_text(json.dumps({
                "class": "Square", "signature": "Tensor input, Tensor out",
                "contract": "example.square", "attributes": {},
                "arguments": {"input": "input", "out": "out"},
            }))

            def bridge(contract):
                out = folder / contract.stem
                compiler.generate(ROOT / "legacy/frozen/infiniops-1ca4777",
                                  [{"operator": "cast", "class_name": "Cast"}],
                                  out / "include", contract_catalog=[contract], additions=[facade])
                return (out / "src/compat_square.cc").read_bytes()

            self.assertEqual(bridge(compact), bridge(full))

    def test_typed_facade_preserves_projection_and_rejects_incomplete_maps(self):
        source = ROOT / "legacy/infini_tensor/additions/max_pool2d.json"
        if not source.exists():
            self.skipTest("Tensor additions not packaged")
        catalog = [ROOT / "contracts/spatial/max_pool2d.json"]
        frozen = ROOT / "legacy/frozen/infiniops-1ca4777"
        sys.path.insert(0, str(ROOT / "legacy/tools"))
        self.addCleanup(sys.path.pop, 0)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / source.name
            out = Path(tmp) / "generated"
            def generate(spec):
                path.write_text(json.dumps(spec))
                compiler.generate(frozen, [{"operator": "cast", "class_name": "Cast"}],
                                  out, contract_catalog=catalog, additions=[path])
            spec = json.loads(source.read_bytes())
            generate(spec)
            self.assertIn("generated.h", (out / "base/max_pool2d.h").read_text())
            invalid = copy.deepcopy(spec)
            del invalid["attributes"]["ceil_mode"]
            with self.assertRaisesRegex(ValueError, "incomplete typed projection"):
                generate(invalid)
            invalid = copy.deepcopy(spec)
            invalid["arguments"].update(input=None, indices="input")
            with self.assertRaisesRegex(ValueError, "missing required tensor"):
                generate(invalid)

    def test_inventory_rejects_missing_or_inconsistent_inputs(self):
        frozen = ROOT / "legacy/frozen/infiniops-1ca4777"
        manifest = fixed_inputs() / "source-manifest.json"
        files = sorted((ROOT / "legacy/lm/mappings").rglob("*.json"))
        with self.assertRaisesRegex(ValueError, "missing mapping"):
            compiler.mapped_entries(frozen, manifest, [])
        with tempfile.TemporaryDirectory() as tmp:
            changed = Path(tmp) / "changed.json"
            row = json.loads(files[0].read_bytes())
            row["public_class"] += "Changed"
            changed.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "conflicting classes"):
                compiler.mapped_entries(frozen, manifest, files + [changed])
            with self.assertRaisesRegex(ValueError, "does not match frozen declaration"):
                compiler.mapped_entries(frozen, manifest, [changed, *files[1:]])
            data = json.loads(manifest.read_bytes())
            data["capabilities"].append(data["capabilities"][0])
            changed.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "duplicate capability"):
                compiler.mapped_entries(frozen, changed, files)

    def test_fixed_infinitensor_header_adds_to_lm_compatibility_catalog(self):
        primary = ROOT / "legacy/frozen/infiniops-1ca4777"
        extra = ROOT / "legacy/frozen/infiniops-f43ba8c"
        avg_pool = extra / "src/base/avg_pool2d.h"
        self.assertEqual(
            hashlib.sha256(avg_pool.read_bytes()).hexdigest(),
            "ce0cec67e4fe57318bbeda78c5c1ead5959e325782f1147697208b65041e2b37",
        )
        lm_entries = [{"operator": "rms_norm", "class_name": "RmsNorm"}]
        entries = [*lm_entries, {"operator": "avg_pool2d", "class_name": "AvgPool2d"}]
        compatibility_inputs = {
            "contract_catalog": [ROOT / "contracts/normalization/rms_norm.json"],
            "compatibility_maps": [ROOT / "legacy/lm/mappings/rms_norm.json"],
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = compiler.generate(primary, lm_entries, root / "lm/include", **compatibility_inputs)
            catalog = compiler.generate(
                primary, entries, root / "both/include", additional_source=extra, **compatibility_inputs,
            )
            self.assertEqual([c for c in catalog if c["class_name"] == "RmsNorm"], original)
            pooling = [entry for entry in catalog if entry["class_name"] == "AvgPool2d"]
            self.assertEqual(len(pooling), 1)
            self.assertEqual(
                [argument["type"] for argument in pooling[0]["arguments"]],
                ["Tensor", "std::vector<int64_t>", "std::vector<int64_t>",
                 "std::vector<int64_t>", "bool", "bool", "std::optional<int64_t>", "Tensor"],
            )
            for header in ("dispatcher.h", "base/rms_norm.h"):
                self.assertEqual(
                    (root / "lm/include" / header).read_bytes(),
                    (root / "both/include" / header).read_bytes(),
                )
            output = root / "both/include"
            unowned = output / "base/unowned.h"
            unowned.write_text("// not generated\n", encoding="utf-8")
            self.assertTrue((output / "base/avg_pool2d.h").is_file())
            self.assertEqual(compiler.generate(primary, lm_entries, output, **compatibility_inputs), original)
            self.assertFalse((output / "base/avg_pool2d.h").exists())
            self.assertFalse((output.parent / "src/compat_avg_pool2d.cc").exists())
            self.assertTrue(unowned.is_file())
            self.assertEqual(
                (output / "infini/ops/compat/generated.h").read_bytes(),
                (root / "lm/include/infini/ops/compat/generated.h").read_bytes(),
            )

    def test_additional_declarations_require_exact_hashes_and_disjoint_ownership(self):
        primary = ROOT / "legacy/frozen/infiniops-1ca4777"
        frozen = ROOT / "legacy/frozen/infiniops-f43ba8c"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            extra = root / "extra"
            manifest = extra / "public-inputs.json"
            path = extra / "src/base/avg_pool2d.h"
            path.parent.mkdir(parents=True)
            manifest.write_bytes((frozen / manifest.name).read_bytes())
            path.write_bytes((frozen / "src/base/avg_pool2d.h").read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "additional legacy header hash mismatch"):
                compiler.verified_additional_headers(primary, extra)

            relative = "src/base/rms_norm.h"
            declaration = (primary / relative).read_bytes()
            (extra / relative).write_bytes(declaration)
            manifest.write_text(json.dumps({"files": {relative: hashlib.sha256(declaration).hexdigest()}}),
                                encoding="utf-8")
            missing_primary = root / "missing-primary"
            missing_primary.mkdir()
            (missing_primary / manifest.name).write_bytes((primary / manifest.name).read_bytes())
            with self.assertRaisesRegex(ValueError, "overlaps the primary source"):
                compiler.verified_additional_headers(missing_primary, extra)

            manifest.write_text('{"files": {}}', encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                compiler.generate(primary, [{"operator": "avg_pool2d", "class_name": "AvgPool2d"}],
                                  root / "include", additional_source=extra)

    def test_sampling_keeps_frozen_rng_arguments_and_slot(self):
        name = "top_k_top_p_sampling_from_logits"
        source = ROOT / "legacy/frozen/infiniops-1ca4777"
        entries = [r for r in mapped_entries() if r["operator"] == name]
        contract = ROOT / f"contracts/sampling/{name}.json"
        mapping = ROOT / f"legacy/lm/mappings/{name}.json"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "include"
            old = compiler.generate(source, entries, output)
            new = compiler.generate(source, entries, output, contract_catalog=[contract], compatibility_maps=[mapping])
            self.assertEqual([(r["key"], r["hash"], r["dynamic_arguments"]) for r in old],
                             [(r["key"], r["hash"], r["dynamic_arguments"]) for r in new])
            self.assertEqual(new[0]["dynamic_arguments"], [7, 8])
            bridge = (output.parent / f"src/compat_{name}.cc").read_text()
            self.assertIn("args.seed, args.offset", bridge)
            header = (output / "infini/ops/compat/generated.h").read_text()
            self.assertIn("default_implementation_index = 16", header)
            data = json.loads(mapping.read_text())
            del data["overloads"][0]["canonical_invocation"]["offset"]
            invalid = Path(directory) / "invalid.json"
            invalid.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "does not cover invocation"):
                compiler.read_mapping_inputs([invalid], [contract])

    def test_spatial_mappings_preserve_legacy_types_and_own_derived_options(self):
        source = ROOT / "legacy/frozen/infiniops-1ca4777"
        cases = (("convolution", "Convolution", "convolution"), ("pad", "Pad", "pad_constant"),
                 ("upsample_bilinear2d", "UpsampleBilinear2d", "resize_bilinear2d"))
        with tempfile.TemporaryDirectory() as directory:
            for name, cls, modern in cases:
                entries = [r for r in mapped_entries() if r["class_name"] == cls]
                contract = ROOT / f"contracts/spatial/{modern}.json"
                mapping = ROOT / f"legacy/lm/mappings/{name}.json"
                output = Path(directory) / name / "include"
                old = compiler.generate(source, entries, output)
                new = compiler.generate(source, entries, output, contract_catalog=[contract], compatibility_maps=[mapping])
                self.assertEqual([(r["key"], r["hash"]) for r in old], [(r["key"], r["hash"]) for r in new])
                self.assertIn("canonical_contract", new[0])
                bridge = (output.parent / f"src/compat_{name}.cc").read_text()
                self.assertIn({"pad": "std::string, std::optional<double>",
                               "convolution": "bool, std::vector<int64_t>",
                               "upsample_bilinear2d": "const Tensor&, std::vector<int64_t>"}[name], bridge)

    def test_declaration_only_map_freezes_rejection_without_inventing_a_contract(self):
        source = ROOT / "legacy/frozen/infiniops-1ca4777"
        entries = [r for r in mapped_entries() if r["class_name"] == "UpsampleBicubic2d"]
        mapping = ROOT / "legacy/lm/mappings/upsample_bicubic2d.json"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "include"
            old = compiler.generate(source, entries, output)
            new = compiler.generate(source, entries, output, compatibility_maps=[mapping])
            self.assertEqual([(r["key"], r["hash"]) for r in old], [(r["key"], r["hash"]) for r in new])
            self.assertTrue(new[0]["declaration_only"])
            self.assertIn("legacy_unsupported", new[0])
            self.assertNotIn("canonical_contract", new[0])
            self.assertNotIn("CanonicalMapping", (output.parent / "src/compat_upsample_bicubic2d.cc").read_text())
            for mutation in (lambda d: d.update(contract={}), lambda d: d.update(declaration_only=False),
                             lambda d: d["overloads"][0].update(execution="native_overload"),
                             lambda d: d["overloads"][0].update(reason=""),
                             lambda d: d["overloads"][0]["arguments"][0].update(type="Expression()")):
                data = json.loads(mapping.read_text());mutation(data)
                invalid = Path(directory) / "invalid.json";invalid.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    compiler.read_mapping_inputs([invalid], [])
            audit_spec = importlib.util.spec_from_file_location("audit_lm_contracts", ROOT / "legacy/tools/audit_lm_contracts.py")
            audit = importlib.util.module_from_spec(audit_spec);audit_spec.loader.exec_module(audit)
            manifest = {"capabilities": [{"operator": "upsample_bicubic2d", "devices": [], "public_api_only": True}], "providers": []}
            report = audit.audit(new, manifest)
            self.assertEqual(report["legacy_unsupported_overload_count"], 1)
            self.assertEqual(report["fully_mapped_operator_count"], 0)
            self.assertEqual(report["fully_accounted_operator_count"], 1)
            for change in ({"public_api_only": False}, {"devices": ["nvidia"]}):
                invalid = copy.deepcopy(manifest);invalid["capabilities"][0].update(change)
                with self.assertRaisesRegex(ValueError, "contradicts frozen"):
                    audit.audit(new, invalid)
            invalid = copy.deepcopy(manifest);invalid["providers"] = [{"operator": "upsample_bicubic2d"}]
            with self.assertRaisesRegex(ValueError, "contradicts frozen"):
                audit.audit(new, invalid)

    def test_w4_optional_native_views_are_owned_and_frozen_signatures_unchanged(self):
        source = ROOT / "legacy/frozen/infiniops-1ca4777"
        cases = (("w4_marlin_parameters", "W4MarlinParameters"),
                 ("w4_marlin_repack", "W4MarlinRepack"), ("w4_marlin_gemm", "W4MarlinGemm"))
        with tempfile.TemporaryDirectory() as directory:
            for name, cls in cases:
                entries = [r for r in mapped_entries() if r["class_name"] == cls]
                contract = ROOT / f"contracts/quantization/{name}.json"
                mapping = ROOT / f"legacy/lm/mappings/{name}.json"
                output = Path(directory) / name / "include"
                old = compiler.generate(source, entries, output)
                new = compiler.generate(source, entries, output, contract_catalog=[contract], compatibility_maps=[mapping])
                self.assertEqual([(r["key"], r["hash"]) for r in old], [(r["key"], r["hash"]) for r in new])
                self.assertIn("canonical_contract", new[0])
                bridge = (output.parent / f"src/compat_{name}.cc").read_text()
                self.assertIn("w4_optional_i32(args.", bridge)
                # Converted views are values, never references to temporaries.
                if name == "w4_marlin_gemm":
                    self.assertIn("const Tensor&, const Tensor&, const Tensor&, Tensor, Tensor, Tensor, Tensor,", bridge)
                    self.assertIn("w4_optional_float(args.bias, args.a)", bridge)
            contract = ROOT / "contracts/quantization/w4_marlin_gemm.json"
            original = json.loads((ROOT / "legacy/lm/mappings/w4_marlin_gemm.json").read_text())
            for change in ({"native_conversion": "f();"}, {"argument": "a"}, {"inputs": []},
                           {"inputs": ["a", "zeros"]}, {"inputs": ["zeros", "not_a_field"]},
                           {"argument": []}, {"unknown": "expression"}):
                invalid = copy.deepcopy(original)
                invalid["overloads"][0]["canonical_arguments"]["zeros"].update(change)
                path = Path(directory) / "invalid.json"
                path.write_text(json.dumps(invalid))
                with self.assertRaisesRegex(ValueError, "invalid native optional tensor conversion|missing or used more than once"):
                    compiler.read_mapping_inputs([path], [contract])

    def test_state_pool_contracts_keep_frozen_signatures_and_own_chunk_hint(self):
        source = ROOT / "legacy/frozen/infiniops-1ca4777"
        cases = (("causal_conv1d", "CausalConv1d"), ("chunk_gated_delta_rule", "ChunkGatedDeltaRule"),
                 ("recurrent_gated_delta_rule", "RecurrentGatedDeltaRule"))
        with tempfile.TemporaryDirectory() as directory:
            for name, cls in cases:
                entries = [r for r in mapped_entries() if r["class_name"] == cls]
                contract = ROOT / f"contracts/sequence/{name}.json"
                mapping = ROOT / f"legacy/lm/mappings/{name}.json"
                output = Path(directory) / name / "include"
                old = compiler.generate(source, entries, output)
                new = compiler.generate(source, entries, output, contract_catalog=[contract], compatibility_maps=[mapping])
                self.assertEqual([(r["key"], r["hash"]) for r in old], [(r["key"], r["hash"]) for r in new])
                self.assertIn("canonical_contract", new[0])
                if name == "chunk_gated_delta_rule":
                    bridge = (output.parent / f"src/compat_{name}.cc").read_text()
                    self.assertIn("state_chunk_size(attrs.chunk_size)", bridge)
                    self.assertIn("const bool&, size_t> ChunkGatedDeltaRuleCanonicalMapping::arguments", bridge)

    def test_kv_attention_short_defaults_and_configuration_preserve_frozen_abi(self):
        source = ROOT / "legacy/frozen/infiniops-1ca4777"
        entries = [r for r in mapped_entries() if r["class_name"] == "FlashAttnWithKvcache"]
        contract = ROOT / "contracts/attention/attention_with_kv_cache.json"
        mapping = ROOT / "legacy/lm/mappings/flash_attn_with_kvcache.json"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "include"
            old = compiler.generate(source, entries, output)
            new = compiler.generate(source, entries, output, contract_catalog=[contract], compatibility_maps=[mapping])
            self.assertEqual([(r["key"], r["hash"]) for r in old], [(r["key"], r["hash"]) for r in new])
            self.assertIn("canonical_contract", new[0])
            self.assertIn("legacy_unsupported", new[1])
            self.assertIn("canonical_contract", new[2])
            bridge = (output.parent / "src/compat_flash_attn_with_kvcache.cc").read_text()
            self.assertIn("attention_kv_config(attrs.logical_kv_upper_bound)", bridge)
            self.assertIn("attention_has_lse(args.softmax_lse)", bridge)
            for index, field, value, message in (
                (0, "q", None, "mapped tensor type differs"),
                (0, "cache_seqlens", {"expression": "nullopt"}, "mapped tensor type differs"),
                (2, "cache_seqlens", None, "missing or used more than once")):
                invalid = json.loads(mapping.read_text())
                invalid["overloads"][index]["canonical_arguments"][field] = value
                path = Path(directory) / "invalid.json"
                path.write_text(json.dumps(invalid))
                with self.assertRaisesRegex(ValueError, message):
                    compiler.read_mapping_inputs([path], [contract])
            invalid = json.loads(mapping.read_text())
            invalid["canonical_prepare_overload"] = 0
            path = Path(directory) / "short-prepare.json"
            path.write_text(json.dumps(invalid))
            with self.assertRaisesRegex(ValueError, "requires explicit tensor arguments"):
                compiler.read_mapping_inputs([path], [contract])

    def test_varlen_inference_mapping_preserves_full_and_rejected_short_overloads(self):
        source = ROOT / "legacy/frozen/infiniops-1ca4777"
        entries = [r for r in mapped_entries() if r["class_name"] == "FlashAttnVarlenFunc"]
        contract = ROOT / "contracts/attention/flash_attn_varlen_func.json"
        mapping = ROOT / "legacy/lm/mappings/flash_attn_varlen_func.json"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "include"
            old = compiler.generate(source, entries, output)
            new = compiler.generate(source, entries, output, contract_catalog=[contract], compatibility_maps=[mapping])
            self.assertEqual([(r["key"], r["hash"]) for r in old], [(r["key"], r["hash"]) for r in new])
            self.assertIn("legacy_unsupported", new[0])
            self.assertEqual(new[1]["canonical_contract"]["id"], "infini.flash_attn_varlen_func")
            bridge = (output.parent / "src/compat_flash_attn_varlen_func.cc").read_text()
            self.assertIn("attention_empty_mask(args.q, args.softmax_lse)", bridge)
            self.assertIn("attention_has_lse(args.softmax_lse)", bridge)
            self.assertIn("const std::optional<Tensor>&, std::optional<Tensor>> FlashAttnVarlenFuncCanonicalMapping::arguments", bridge)
            data = json.loads(mapping.read_text())
            data["canonical_prepare_overload"] = 0
            path = Path(directory) / "invalid.json"
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "cannot use an unsupported legacy overload"):
                compiler.read_mapping_inputs([path], [contract])

    def test_cache_auto_projection_owns_metadata_without_changing_legacy_api(self):
        source = ROOT / "legacy/frozen/infiniops-1ca4777"
        entries = [r for r in mapped_entries() if r["class_name"] == "ReshapeAndCacheFlash"]
        contract = ROOT / "contracts/attention/reshape_and_cache_flash.json"
        mapping = ROOT / "legacy/lm/mappings/reshape_and_cache_flash.json"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "include"
            old = compiler.generate(source, entries, output)
            new = compiler.generate(source, entries, output, contract_catalog=[contract], compatibility_maps=[mapping])
            self.assertEqual([(r["key"], r["hash"]) for r in old], [(r["key"], r["hash"]) for r in new])
            bridge = (output.parent / "src/compat_reshape_and_cache_flash.cc").read_text()
            self.assertIn("const Tensor&, const Tensor&, const Tensor&, Tensor, Tensor, std::string, const Tensor&, const Tensor&", bridge)
            self.assertEqual(bridge.count("cache_auto_scale(args.key)"), 2)
            self.assertIn("cache_auto_mode(args.key)", bridge)
            for change in ({"symbol": "get_scale();"}, {"inputs": ["missing"]}):
                invalid = json.loads(mapping.read_text())
                invalid["overloads"][0]["derived_arguments"]["k_scale"].update(change)
                path = Path(directory) / "invalid.json"
                path.write_text(json.dumps(invalid))
                with self.assertRaisesRegex(ValueError, "invalid metadata-derived"):
                    compiler.read_mapping_inputs([path], [contract])

    def test_expert_counts_are_inferred_without_changing_frozen_overloads(self):
        source = ROOT / "legacy/frozen/infiniops-1ca4777"
        entries = [row for row in mapped_entries() if row["class_name"] == "DeepseekMoe"]
        contract = ROOT / "contracts/moe/routed_swiglu_moe.json"
        mapping = ROOT / "legacy/lm/mappings/deepseek_moe.json"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "include"
            old = compiler.generate(source, entries, output)
            new = compiler.generate(source, entries, output, contract_catalog=[contract], compatibility_maps=[mapping])
            self.assertEqual([(r["key"], r["hash"]) for r in old], [(r["key"], r["hash"]) for r in new])
            bridge = (output.parent / "src/compat_deepseek_moe.cc").read_text()
            self.assertIn("deepseek_intermediate(args.gate)", bridge)
            self.assertIn("deepseek_experts(args.gate)", bridge)
            self.assertIn("size_t, size_t> DeepseekMoeToRoutedSwigluMoeCanonicalMapping::arguments", bridge)
            for change in ({"symbol": "execute();"}, {"inputs": ["missing"]}):
                data = json.loads(mapping.read_text())
                data["overloads"][0]["derived_arguments"]["intermediate"].update(change)
                invalid = Path(directory) / "bad.json"
                invalid.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, "invalid metadata-derived"):
                    compiler.read_mapping_inputs([invalid], [contract])

    def test_rotary_mapping_preserves_frozen_default_arguments(self):
        source = ROOT / "legacy/frozen/infiniops-1ca4777"
        entries = [row for row in mapped_entries() if row["class_name"] == "RotaryEmbedding"]
        contract = ROOT / "contracts/position/rotary_embedding.json"
        mapping = ROOT / "legacy/lm/mappings/rotary_embedding.json"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "include"
            old = compiler.generate(source, entries, output)
            new = compiler.generate(source, entries, output, contract_catalog=[contract], compatibility_maps=[mapping])
            self.assertEqual([(r["key"], r["hash"]) for r in old], [(r["key"], r["hash"]) for r in new])
            bad = json.loads(mapping.read_text())
            bad["overloads"][0]["arguments"][-1]["default"] = "true"
            invalid = Path(directory) / "bad.json"
            invalid.write_text(json.dumps(bad))
            with self.assertRaisesRegex(ValueError, "explicit compatibility signatures differ"):
                compiler.generate(source, entries, output, contract_catalog=[contract], compatibility_maps=[invalid])

    def test_gelu_projects_typed_mode_without_changing_the_legacy_signature(self):
        source = ROOT / "legacy/frozen/infiniops-1ca4777"
        entries = [entry for entry in mapped_entries() if entry["class_name"] == "Gelu"]
        contract = ROOT / "contracts/activation/gelu.json"
        mapping = ROOT / "legacy/lm/mappings/gelu.json"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "include"
            old = compiler.generate(source, entries, output)
            new = compiler.generate(source, entries, output, contract_catalog=[contract], compatibility_maps=[mapping])
            self.assertEqual([(r["key"], r["hash"]) for r in old],
                             [(r["key"], r["hash"]) for r in new])
            bridge = (output.parent / "src/compat_gelu.cc").read_text()
            self.assertIn("gelu_legacy_mode(attrs.tanh_approximation)", bridge)
            self.assertIn("std::tuple<const Tensor&, std::string, const Tensor&> GeluCanonicalMapping::arguments", bridge)
            self.assertIn("const std::string& approximate", bridge)
            invalid = json.loads(mapping.read_text())
            invalid["overloads"][0]["canonical_attributes"]["tanh_approximation"]["native_conversion"] = "get_config();"
            path = Path(directory) / "invalid.json"
            path.write_text(json.dumps(invalid))
            with self.assertRaisesRegex(ValueError, "invalid native attribute conversion"):
                compiler.read_mapping_inputs([path], [contract])

    def test_split_contracts_keep_one_frozen_overload_family(self):
        source = ROOT / "legacy/frozen/infiniops-1ca4777"
        entries = [entry for entry in mapped_entries() if entry["class_name"] == "Mul"]
        names = ("mul", "mul_scalar")
        contracts = [ROOT / f"contracts/arithmetic/{name}.json" for name in names]
        mappings = [ROOT / f"legacy/lm/mappings/{name}.json" for name in names]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "include"
            baseline = compiler.generate(source, entries, output)
            result = compiler.generate(source, entries, output, contract_catalog=contracts,
                                       compatibility_maps=mappings[::-1])
            self.assertEqual([(row["key"], row["hash"]) for row in baseline],
                             [(row["key"], row["hash"]) for row in result])
            self.assertEqual([row["canonical_contract"]["overload"] for row in result],
                             ["Tensor.Tensor.out", "Tensor.Scalar.out"])
            header = (output / "infini/ops/compat/generated.h").read_text()
            self.assertEqual(header.count("struct ExecutionFamily<Mul>"), 1)
            self.assertEqual(header.count("add_canonical_native_view<Mul,"), 2)
            self.assertIn("using Invocation = MulOverload1;", header)
            with self.assertRaisesRegex(ValueError, "do not cover the frozen header"):
                compiler.generate(source, entries, output, contract_catalog=contracts,
                                  compatibility_maps=mappings[:1])
            rows = compiler.read_mapping_inputs(mappings, contracts)["Mul"]
            frozen = source / "src/base/mul.h"
            with self.assertRaisesRegex(ValueError, "duplicate legacy overload mapping"):
                compiler.match_legacy_overloads(compiler.signatures(frozen.read_text()),
                                                rows + rows[:1], hashlib.sha256(frozen.read_bytes()).hexdigest())

    def test_gemm_projects_native_configuration_without_changing_legacy_arity(self):
        source = ROOT / "legacy/frozen/infiniops-1ca4777"
        entries = [entry for entry in mapped_entries() if entry["class_name"] == "Gemm"]
        contract = ROOT / "contracts/linear_algebra/gemm.json"
        mapping = ROOT / "legacy/lm/mappings/gemm.json"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "include"
            old = compiler.generate(source, entries, output)
            new = compiler.generate(source, entries, output, contract_catalog=[contract], compatibility_maps=[mapping])
            self.assertEqual([(r["key"], r["hash"]) for r in old],
                             [(r["key"], r["hash"]) for r in new])
            header = (output / "infini/ops/compat/generated.h").read_text()
            self.assertIn("static const std::optional<Tensor> fixed_2 = std::nullopt;", header)
            self.assertIn("static const std::optional<float> fixed_4 = std::nullopt;", header)
            self.assertIn("args.a, args.b, fixed_2, attrs.alpha, fixed_4, attrs.trans_a, attrs.trans_b, args.y", header)
            bridge = (output.parent / "src/compat_gemm.cc").read_text()
            self.assertIn("gemm_config(attrs.full_fp32)", bridge)
            for field in ("allow_reduced_precision_reduction", "allow_split_k"):
                self.assertIn(f"attrs.{field} != Contract::Attrs{{}}.{field}", bridge)
                self.assertNotIn(f"attrs.{field}", header)
            invalid = json.loads(mapping.read_text(encoding="utf-8"))
            invalid["overloads"][0]["canonical_attributes"]["allow_split_k"]["literal"] = False
            wrong = Path(directory) / "wrong.json"
            wrong.write_text(json.dumps(invalid))
            with self.assertRaisesRegex(ValueError, "mapped default differs"):
                compiler.read_mapping_inputs([wrong], [contract])

    def test_output_only_contract_preserves_legacy_metadata_and_rejected_overload(self):
        source = ROOT / "legacy/frozen/infiniops-1ca4777"
        entries = [entry for entry in mapped_entries() if entry["class_name"] == "Fill"]
        contract = ROOT / "contracts/creation/fill.json"
        mapping = ROOT / "legacy/lm/mappings/fill.json"
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "include"
            old = compiler.generate(source, entries, output)
            new = compiler.generate(source, entries, output, contract_catalog=[contract], compatibility_maps=[mapping])
            self.assertEqual([(r["key"], r["hash"]) for r in old],
                             [(r["key"], r["hash"]) for r in new])
            self.assertEqual(new[0]["canonical_contract"]["id"], "infini.fill")
            self.assertIn("legacy_unsupported", new[1])
            self.assertNotIn("canonical_contract", new[1])
            header = (output / "infini/ops/compat/generated.h").read_text()
            self.assertIn("return {args.out, attrs.value, args.out};", header)
            self.assertIn("add_overload<Fill, Concrete, FillOverload1>", header)
            modified = json.loads(mapping.read_text())
            modified["canonical_prepare_overload"] = 1
            bad = Path(directory) / "bad.json"
            bad.write_text(json.dumps(modified))
            with self.assertRaisesRegex(ValueError, "cannot use an unsupported legacy overload"):
                compiler.generate(source, entries, output, contract_catalog=[contract], compatibility_maps=[bad])

    def test_explicit_canonical_facades_and_native_mapping(self):
        source = ROOT / "legacy/frozen/infiniops-1ca4777"
        entries = mapped_entries()
        entries = [entry for entry in entries if entry["class_name"] == "RmsNorm"]
        contract = ROOT / "contracts/normalization/rms_norm.json"
        mapping_path = ROOT / "legacy/lm/mappings/rms_norm.json"
        mapping = json.loads(mapping_path.read_text())
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "include"
            baseline = compiler.generate(source, entries, output)
            catalog = compiler.generate(
                source,
                entries,
                output,
                contract_catalog=[contract],
                compatibility_maps=[mapping_path],
            )
            self.assertEqual(
                [(x["key"], x["hash"]) for x in baseline],
                [(x["key"], x["hash"]) for x in catalog],
            )
            self.assertEqual(len(catalog), 2)
            for view, overload in zip(catalog, mapping["overloads"]):
                self.assertEqual(view["canonical_contract"]["id"], "infini.rms_norm")
                self.assertEqual(view["compatibility_mapping"]["projection"], overload)
                self.assertEqual(
                    view["arguments"],
                    [dict(arg, default="") for arg in overload["arguments"]],
                )
            header = (output / "infini/ops/compat/generated.h").read_text()
            self.assertIn("using Contract = contracts::RmsNorm;", header)
            self.assertIn("using Invocation = RmsNormOverload0;", header)
            self.assertIn(
                "return {args.input, args.weight, attrs.eps, args.out};", header
            )
            self.assertIn(
                "static Invocation::Args arguments(const Contract::Args& args, "
                "const Contract::Attrs& attrs)",
                header,
            )
            self.assertNotIn("std::make_tuple(args.input", header)
            self.assertIn(
                "add_canonical_native_view<RmsNorm, Concrete, RmsNormCanonicalMapping>",
                header,
            )
            self.assertIn("static INFINIOPS_API Support supports(", header)
            qualifier = compiler.wire_mapping(mapping, private=True)["provider_qualification"]
            self.assertNotIn(qualifier["header"], header)
            self.assertNotIn(qualifier["symbol"], header)
            bridge = (output.parent / "src/compat_rms_norm.cc").read_text()
            self.assertIn(f"#include <{qualifier['header']}>", bridge)
            self.assertIn("Support RmsNormCanonicalMapping::supports(", bridge)
            self.assertIn(
                qualifier["symbol"]
                + "(ctx, args.input, args.weight, args.out, attrs.eps)",
                bridge,
            )
            self.assertEqual(header.count("add_canonical_native_view<"), 1)
            self.assertIn("slot, canonical_qualification(qualification)...);", header)
            bad = Path(directory) / "bad.json"
            mutations = [
                lambda x: x.update(frozen_header_sha256="0" * 64),
                lambda x: x["overloads"][0]["arguments"][2].update(type="double"),
                lambda x: x["overloads"][1]["canonical_attributes"]["eps"].update(
                    literal=0.25
                ),
                lambda x: x["overloads"][0]["canonical_arguments"].update(out="input"),
                lambda x: x.update(canonical_prepare_overload=1),
                lambda x: x["provider_qualification"].update(header="../private.h"),
                lambda x: x["provider_qualification"].update(version=2),
                lambda x: x["provider_qualification"].update(symbol="bad_v3"),
                lambda x: x.update(unexpected=True),
                lambda x: x["contract"].update(version=999),
            ]
            for mutate in mutations:
                altered = copy.deepcopy(mapping)
                mutate(altered)
                bad.write_text(json.dumps(altered))
                with self.assertRaises(ValueError):
                    compiler.generate(
                        source,
                        entries,
                        output,
                        contract_catalog=[contract],
                        compatibility_maps=[bad],
                    )
            bad.write_text(
                mapping_path.read_text().replace(
                    '"version": 1,', '"version": 1, "version": 1,', 1
                )
            )
            with self.assertRaisesRegex(ValueError, "duplicate JSON field"):
                compiler.generate(
                    source,
                    entries,
                    output,
                    contract_catalog=[contract],
                    compatibility_maps=[bad],
                )
            with self.assertRaisesRegex(ValueError, "duplicate compatibility class"):
                compiler.generate(
                    source,
                    entries,
                    output,
                    contract_catalog=[contract],
                    compatibility_maps=[mapping_path, mapping_path],
                )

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

    def test_configuration_schema_projects_only_selected_types(self):
        field = ["value", "ValueFrom", "exact"]
        spec = {"tag": 11, "fields": [field]}
        generated = "\n".join(compiler.configuration_code({"Probe"}, {
            "Probe": spec, "Excluded": dict(spec, tag=12)}))
        for expression in ("typeid(ProbeConfig)", "typed.value()",
                           "make_shared<const ProbeConfig>", "ProbeConfig::ValueFrom(config)"):
            self.assertIn(expression, generated)
        self.assertNotIn("Excluded", generated)
        with self.assertRaisesRegex(ValueError, "configuration declaration"):
            compiler.configuration_code({"Probe"}, {"Probe": spec, "Other": spec})
        with self.assertRaisesRegex(ValueError, "key encoding"):
            compiler.configuration_code({"Probe"}, {
                "Probe": dict(spec, fields=[["value", "ValueFrom", "invalid"]])})

    def test_fixed_53_generate_once_without_legacy_dispatch(self):
        source = ROOT / "legacy/frozen/infiniops-1ca4777"
        entries = mapped_entries()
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
                    "if (!slot) throw std::invalid_argument("
                    '"operator has no active implementation for this device");'
                )
                self.assertIn(disabled, default_body)
                self.assertIn(inactive, default_body)
                self.assertNotIn("no active legacy provider", default_body)
                # Automatic defaults still require an enabled device and at
                # least one active implementation, just as the fixed SDK did.
                self.assertLess(
                    default_body.index(disabled),
                    default_body.index("compat::frozen_legacy_default_slots("),
                )
                self.assertLess(
                    default_body.index("compat::frozen_legacy_default_slots("),
                    default_body.index(inactive),
                )
                self.assertLess(
                    default_body.index(inactive),
                    default_body.index("return Config::ProductDefault("),
                )
                self.assertIn("? Config::kAutomaticImplementation : *slot", default_body)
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
                self.assertIn(f"using OwnerInterface = Operator<{cls}>;", family)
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
        source = ROOT / "legacy/frozen/infiniops-1ca4777"
        entries = mapped_entries()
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
