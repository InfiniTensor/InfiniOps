"""Storage opt-in is limited to exact audited migration routes."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / (name + ".py"))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class LegacyFusedRegistrationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest = ROOT / "providers/lm_native/source-manifest.json"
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

    def test_direct_nvidia_adapters_preserve_generated_physical_id_and_slot(self):
        self.generate(False, devices=("nvidia",))
        adapters = sorted((ROOT / "legacy/providers/nvidia").glob("*.cu"))
        self.assertTrue(adapters)
        for adapter in adapters:
            with self.subTest(adapter=adapter.name):
                source = adapter.read_text(encoding="utf-8")
                entry = re.search(r"\bvoid (register_lm_native_nvidia_\w+)\(Registry &registry\)", source)
                self.assertIsNotNone(entry)
                generated = (self.output / (entry[1] + ".cu")).read_text(encoding="utf-8")
                expected = re.search(r'registry,\s*"([^"]+)",\s*Device::Type::kNvidia,\s*(\d+)', generated)
                self.assertIsNotNone(expected)

                # Inspect the actual arguments to each registration, including local ID constants.
                # Both call chains append the hash of the selected legacy overload in add_overload.
                body = source[entry.end():]
                constants = dict(re.findall(r'constexpr auto (\w+)\s*=\s*"([^"]+)";', body))
                calls = re.findall(
                    r'\bregistry,\s*"[^"]+",\s*("[^"]+"|\w+),\s*(?:Device::Type::kNvidia|device),\s*(\d+),',
                    body,
                )
                self.assertGreater(len(calls), 0)
                self.assertEqual(len(calls), body.count("compat::add_overload<"))
                for id_argument, slot in calls:
                    actual_id = id_argument.strip('"') if id_argument.startswith('"') else constants[id_argument]
                    self.assertEqual((actual_id, slot), expected.groups())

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
            ROOT / "providers/lm_native",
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
