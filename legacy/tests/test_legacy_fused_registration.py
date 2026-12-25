"""Storage opt-in is limited to exact audited migration routes."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import tempfile
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))
from fixed_inputs import fixed_inputs


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "legacy/tools" / (name + ".py"))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class LegacyFusedRegistrationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest = fixed_inputs() / "source-manifest.json"
        name = "generate_native_registration"
        spec = importlib.util.spec_from_file_location(
            name, ROOT / "legacy/tools" / (name + ".py")
        )
        self.tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.tool)
        self.output = self.root / "registration"

    def generate(self, enabled, devices=("cpu", "nvidia"), **kwargs):
        return self.tool.generate(
            self.manifest, self.output, list(devices), fused_rms=enabled,
            compatibility_root=ROOT / "legacy/lm", **kwargs
        )

    def registrations(self):
        return {
            p.name: p.read_bytes() for p in self.output.glob("register_lm_native_*")
        }

    def test_linear_subset_keeps_cpu_routes_and_cleans_up(self):
        self.generate(False, devices=("cpu",))
        original = self.registrations()
        self.generate(False, devices=("cpu",), nvidia_linear=True)
        added = {f"register_lm_native_nvidia_{name}_0.cu" for name in ("add", "gemm", "copy")}
        self.assertEqual(set(self.registrations()), set(original) | added)
        for path, contents in original.items():
            self.assertEqual((self.output / path).read_bytes(), contents)
        self.generate(False, devices=("cpu",))
        self.assertEqual(original, self.registrations())
        with self.assertRaises(ValueError):
            self.generate(False, nvidia_linear=True)

    def test_direct_adapters_preserve_generated_physical_id_and_slot(self):
        self.generate(False)
        aliases = (self.output / "lm_direct_routes.h").read_text()
        # Five CPU files also build in the standalone Tensor profile without
        # the LM generator. They keep a local fixed-import declaration.
        standalone = {"add", "cat", "relu", "rms_norm", "silu"}
        manifest = json.loads(self.manifest.read_text())
        self.assertEqual(len(manifest["providers"]), 64)
        for item in manifest["providers"]:
            device, op, slot, cls = (item[k] for k in ("device", "operator", "slot", "cpp_name"))
            with self.subTest(device=device, op=op):
                route = f"{device}_{op}_{slot}"
                symbol = f"register_lm_native_{route}"
                physical_id = f'"lm.native.{device}.{op}.{slot}"'
                device_type = {"cpu": "kCpu", "nvidia": "kNvidia"}[device]
                generated = (self.output / (symbol + ".cu")).read_text()
                self.assertIn(f"registry, {physical_id}, Device::Type::{device_type}, {slot},", generated)
                suffix = ".cu" if device == "nvidia" else ".cc"
                adapter = ROOT / "legacy/providers" / device / (op + suffix)
                source = adapter.read_text(encoding="utf-8")
                if device == "cpu" and op in standalone:
                    self.assertIn(f"void {symbol}(", source)
                    self.assertIn(f"id[] = {physical_id}", source)
                    self.assertNotIn("direct_registration.h", source)
                    continue
                self.assertIn(f'char {route}_id[] = {physical_id};', aliases)
                self.assertIn(
                    f"using {route} = fixed_import::PinnedOverloads<{route}_id, {cls}, Concrete, "
                    f"Device::Type::{device_type}, {slot}, {cls}Overload0, Extra...>;",
                    aliases,
                )
                declarations = re.findall(r"INFINIOPS_LEGACY_DIRECT\((\w+),", source)
                if not declarations:
                    self.assertIn(f"void {symbol}(", source)
                    declarations = re.findall(r"compat::direct::(\w+)<", source)
                self.assertEqual(declarations, [route])
                self.assertNotIn("compat::add_overload<", source)
                # Freeze the direct surface independently of generated aliases.
                # Mul spans two mappings and NVIDIA Fill accepts scalar only.
                extra = {"add": 1, "embedding": 2, "flash_attn_varlen_func": 1,
                         "flash_attn_with_kvcache": 2, "gemm": 1, "mul": 1,
                         "rms_norm": 1, "fill": int(device == "cpu")}
                self.assertEqual(re.findall(r"compat::(\w+Overload\d+)", source),
                                 [f"{cls}Overload{i+1}" for i in range(extra.get(op, 0))])

    def test_object_only_adapter_cannot_claim_fused_factory(self):
        route = "nvidia.reshape_and_cache_flash.0"
        self.generate(False, fused_graph=True, object_only_routes=[route])
        audit = json.loads((self.output / "legacy-object-storage-audit.json").read_text())
        ids = [item["physical_provider_id"] for item in audit["qualified_factory_routes"]]
        self.assertEqual(len(ids), 7)
        self.assertNotIn("lm.native." + route, ids)
        with self.assertRaisesRegex(ValueError, "Unknown object-only"):
            self.generate(False, object_only_routes=[route + "1"])

    def test_only_two_physical_routes_change_and_unchanged_files_keep_mtime(self):
        self.assertEqual(self.generate(False), 64)
        before = self.registrations()
        for path in self.output.glob("*.cu"):
            os.utime(path, ns=(1000000000, 1000000000))
        self.assertEqual(self.generate(True), 64)
        after = self.registrations()
        changed = {name for name in before if before[name] != after[name]}
        self.assertEqual(
            changed,
            {
                "register_lm_native_cpu_rms_norm_0.cu",
                "register_lm_native_nvidia_rms_norm_0.cu",
            },
        )
        for name in before:
            if name not in changed:
                self.assertEqual((self.output / name).stat().st_mtime_ns, 1000000000)
            else:
                self.assertEqual(
                    before[name].replace(
                        b"legacy_interface_only", b"legacy_fused_object"
                    ),
                    after[name],
                )
        self.generate(False)
        self.assertEqual(before, self.registrations())
        self.generate(True)
        self.assertEqual(after, self.registrations())

    def test_audit_covers_actual_option_revision_and_routes(self):
        self.generate(True)
        audit = json.loads(
            (self.output / "legacy-object-storage-audit.json").read_text()
        )
        self.assertTrue(audit["enabled"])
        self.assertFalse(audit["borrowed_rms_execution"])
        self.assertFalse(audit["modern_strict_views_have_factory"])
        self.assertTrue(audit["off_and_missing_factory_preserve_object_only_fallback"])
        self.assertEqual(
            audit["source_manifest_sha256"],
            hashlib.sha256(self.manifest.read_bytes()).hexdigest(),
        )
        self.assertEqual(audit["physical_provider_count"], 64)
        self.assertEqual(
            {
                (p["device"], p["operator"], p["slot"])
                for p in audit["qualified_factory_routes"]
            },
            {("cpu", "rms_norm", 0), ("nvidia", "rms_norm", 0)},
        )
        self.generate(False)
        disabled = json.loads(
            (self.output / "legacy-object-storage-audit.json").read_text()
        )
        self.assertFalse(disabled["enabled"])
        self.assertEqual(disabled["qualified_factory_routes"], [])

    def test_device_switch_removes_stale_registration_without_touching_unowned(self):
        self.generate(True)
        sentinel = self.output / "caller-owned.txt"
        sentinel.write_text("keep")
        self.assertEqual(self.generate(True, devices=("cpu",)), 13)
        self.assertEqual(len(self.registrations()), 13)
        self.assertFalse(list(self.output.glob("*.cu")))
        audit = json.loads(
            (self.output / "legacy-object-storage-audit.json").read_text()
        )
        self.assertEqual(
            [p["device"] for p in audit["qualified_factory_routes"]], ["cpu"]
        )
        self.assertEqual(sentinel.read_text(), "keep")

    def test_foreign_revision_and_changed_rms_registration_fail_closed(self):
        original = json.loads(self.manifest.read_text())
        for field, value in (
            ("slot", 1),
            ("cpp_name", "Other"),
            ("header", "native/cpu/ops/other/other.h"),
        ):
            with self.subTest(field=field):
                changed = json.loads(json.dumps(original))
                next(
                    p
                    for p in changed["providers"]
                    if p["operator"] == "rms_norm" and p["device"] == "cpu"
                )[field] = value
                path = self.root / (field + ".json")
                path.write_text(json.dumps(changed))
                with self.assertRaisesRegex(
                    ValueError, "unchanged single original slot"
                ):
                    self.tool.generate(
                        path, self.output, ["cpu", "nvidia"], fused_rms=True
                    )
        original["revision"] = "foreign"
        path = self.root / "revision.json"
        path.write_text(json.dumps(original))
        with self.assertRaisesRegex(ValueError, "pinned native source revision"):
            self.tool.generate(path, self.output, ["cpu"], fused_rms=True)

    def test_invalid_option_is_not_truthy_opt_in(self):
        for value in ("OFF", 1, None):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "boolean"),
            ):
                self.generate(value)

    def test_borrowed_execution_and_storage_are_independent(self):
        output = self.root / "rms"
        module("prepare_native_rms").prepare(
            fixed_inputs(),
            ROOT / "legacy/frozen/infiniops-1ca4777",
            ROOT / "profiles/infini_lm/inputs/stack.lock.json",
            ROOT / "legacy/lm/adapters/rms_norm/recipe.json",
            output,
            ["cpu", "nvidia"],
            True,
        )
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                self.generate(
                    enabled, rms_adapter_audit=output / "rms-execution-audit.json"
                )
                text = (
                    self.output / "register_lm_native_cpu_rms_norm_0.cu"
                ).read_text()
                self.assertIn("lm_rms::Cpu", text)
                self.assertIn(
                    "legacy_fused_object" if enabled else "legacy_interface_only", text
                )
                audit = json.loads(
                    (self.output / "legacy-object-storage-audit.json").read_text()
                )
                self.assertTrue(audit["borrowed_rms_execution"])
                self.assertEqual(audit["enabled"], enabled)

    def test_graph_option_changes_exactly_eight_nvidia_tags(self):
        self.generate(True)
        before = self.registrations()
        self.generate(True, fused_graph=True)
        after = self.registrations()
        expected = {
            f"register_lm_native_{device}_{name}_{slot}.cu"
            for device, name, slot in self.tool.FUSED_GRAPH_ROUTES
        }
        changed = {name for name in before if before[name] != after[name]}
        self.assertEqual(changed, expected)
        self.assertEqual(len(changed), 8)
        for name in before:
            self.assertEqual(
                before[name].replace(b"legacy_interface_only", b"legacy_fused_object")
                if name in changed
                else before[name],
                after[name],
            )
        audit = json.loads(
            (self.output / "legacy-object-storage-audit.json").read_text()
        )
        self.assertEqual(
            {
                (p["device"], p["operator"], p["slot"])
                for p in audit["qualified_factory_routes"]
            },
            self.tool.FUSED_GRAPH_ROUTES
            | {("cpu", "rms_norm", 0), ("nvidia", "rms_norm", 0)},
        )
        self.assertFalse(audit["modern_strict_views_have_factory"])
        self.generate(True, fused_graph=False)
        self.assertEqual(before, self.registrations())

    def test_graph_option_cannot_change_cpu_or_rms_control(self):
        self.generate(False, devices=("cpu",))
        before = self.registrations()
        self.generate(False, devices=("cpu",), fused_graph=True)
        self.assertEqual(before, self.registrations())
        self.generate(False, fused_graph=True)
        audit = json.loads(
            (self.output / "legacy-object-storage-audit.json").read_text()
        )
        self.assertEqual(len(audit["qualified_factory_routes"]), 8)
        self.assertTrue(
            all(
                p["device"] == "nvidia" and p["operator"] != "rms_norm"
                for p in audit["qualified_factory_routes"]
            )
        )

    def test_graph_storage_rejects_unreviewed_manifest_and_non_boolean_flag(self):
        value = json.loads(self.manifest.read_text())
        value["providers"][0]["slot"] = 17
        path = self.root / "unreviewed.json"
        path.write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "audited pinned manifest"):
            self.tool.generate(path, self.output, ["cpu", "nvidia"], fused_graph=True)
        for flag in ("ON", 1, None):
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "boolean"):
                self.generate(True, fused_graph=flag)


if __name__ == "__main__":
    unittest.main()
