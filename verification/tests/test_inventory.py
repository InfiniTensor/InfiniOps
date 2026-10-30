"""Lexical inventory behavior and frozen source inventory regression tests."""

import json
from pathlib import Path
import tempfile
import unittest

from conformance.inventory import (
    PROFILE,
    collect_inventory,
    dependency_references,
    mask_cpp,
    public_headers,
    read_profile,
    scan_lm,
)
from conformance.sources import SourceError


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "csrc/models/demo").mkdir(parents=True)

    def test_operator_types_calls_and_lines_are_discovered_not_counted_as_one(self):
        source = """// infini::ops::FalseOperator::Call(x);
const char *s = "infini::ops::StringOperator::Make(x)";
/* infini::ops::AlsoFalse::CanMake(x); */
auto raw = R"text(infini::ops::RawOperator::Call(x))text";
infini::ops::GemmConfig config;
infini::ops::Handle *handle;
infinilm::execution::submit<
    infini::ops::Gemm>(config, x);
auto a = infini::ops::Gemm::Call(x);
auto b = OpsKey::Make(config);
auto c = OpsKey::CanMake(config);
auto d = infini::ops::Gemm::DefaultConfig(x);
infini::ops::Unknown value;

#include <infini/ops.h>
"""
        (self.root / "csrc/model.cpp").write_text(source, encoding="utf-8")
        result = scan_lm(self.root, {"Gemm": {}})
        self.assertEqual(
            {r["symbol"] for r in result["references"]},
            {"Gemm", "GemmConfig", "Handle", "Unknown"},
        )
        by_symbol = {r["symbol"]: r for r in result["references"]}
        self.assertEqual(by_symbol["GemmConfig"]["category"], "configuration_type")
        self.assertEqual(by_symbol["Handle"]["category"], "infrastructure_type")
        self.assertEqual(by_symbol["Unknown"]["category"], "unresolved_ops_symbol")
        calls = {r["form"]: r for r in result["call_forms"]}
        self.assertEqual(
            set(calls), {"Call", "Make", "CanMake", "DefaultConfig", "submit"}
        )
        self.assertEqual(calls["submit"]["line"], 7)
        self.assertEqual(calls["submit"]["template_argument"], "infini::ops::Gemm")
        self.assertEqual(calls["Call"]["line"], 9)
        self.assertEqual(result["includes"][0]["line"], 15)
        self.assertEqual(source.count("\n"), mask_cpp(source).count("\n"))

    def test_model_registration_macro_token_and_direct_string(self):
        source = """#define INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(model_type, ModelT, ConfigCreatorFn) body
// INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(false_model, Class, Config);
INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    demo_model, Model, Config);
register_model_config("direct_model", config);
const char *text = R"(register_model_config("fake_model", config))";
"""
        (self.root / "csrc/model.cpp").write_text(source, encoding="utf-8")
        result = scan_lm(self.root, {})
        self.assertEqual(result["models"]["directories"], ["demo"])
        self.assertEqual(
            [(r["model_type"], r["line"]) for r in result["models"]["registrations"]],
            [("demo_model", 3), ("direct_model", 5)],
        )

    def test_operator_declarations_do_not_treat_config_as_operator(self):
        path = self.root / "include/infini/ops/gemm.h"
        path.parent.mkdir(parents=True)
        path.write_text(
            "struct GemmConfig {};\nclass Gemm : public Operator<Gemm> {};\n",
            encoding="utf-8",
        )
        headers, classes = public_headers(self.root)
        self.assertEqual(set(classes), {"Gemm"})
        self.assertEqual(classes["Gemm"]["line"], 2)
        self.assertEqual(headers[0]["operator_classes"], ["Gemm"])

    def test_runtime_scan_uses_case_sensitive_posix_path_order(self):
        names = ["apple.cpp", "stem/inside.cpp", "Zebra.cpp", "stem.hpp"]
        for name in names:
            path = self.root / "csrc" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                "#include <infini/ops.h>\ninfini::ops::Gemm::Call(x);\n",
                encoding="utf-8",
            )
        result = scan_lm(self.root, {"Gemm": {}})
        expected = ["csrc/" + name for name in sorted(names)]
        for section in ("references", "call_forms", "includes"):
            self.assertEqual([row["path"] for row in result[section]], expected)

    def test_public_headers_use_case_sensitive_posix_path_order(self):
        names = ["apple.h", "stem/inside.h", "Zebra.h", "stem.h"]
        for index, name in enumerate(names):
            path = self.root / "include" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                f"class Op{index} : public Operator<Op{index}> {{}};\n",
                encoding="utf-8",
            )
        headers, _ = public_headers(self.root)
        self.assertEqual(
            [row["path"] for row in headers],
            ["include/" + name for name in sorted(names)],
        )

    def test_dependency_scan_uses_case_sensitive_posix_path_order(self):
        names = ["apple.cmake", "stem/inside.cmake", "Zebra.cmake", "stem.cmake"]
        for name in names:
            path = self.root / "InfiniLM" / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                "find_package(InfiniOps CONFIG REQUIRED)\n", encoding="utf-8"
            )
        references = dependency_references(self.root)
        self.assertEqual([row["path"] for row in references], sorted(names))

    def test_profile_preserves_slots_and_api_only_without_runtime_pass(self):
        path = self.root / PROFILE
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps(
                {
                    "gemm": {"implementations": [0, 16]},
                    "upsample_bicubic2d": {"public_api_only": True},
                }
            ),
            encoding="utf-8",
        )
        entries = read_profile(self.root)["entries"]
        self.assertEqual(entries[0]["implementation_slots"], [0, 16])
        self.assertTrue(entries[1]["public_api_only"])
        self.assertFalse(any(r["runtime_qualified"] for r in entries))
        for bad in (
            {"implementations": [True]},
            {"implementations": [-1]},
            {"implementations": [0, 0]},
            {"implementations": "0"},
            {"public_api_only": True, "implementations": [0]},
        ):
            path.write_text(json.dumps({"gemm": bad}), encoding="utf-8")
            with self.assertRaises(SourceError):
                read_profile(self.root)


class PinnedInventoryTests(unittest.TestCase):
    def test_checked_in_inventory_records_source_evidence_not_runtime_qualification(
        self,
    ):
        baseline = Path(__file__).resolve().parents[1] / "baseline/lm-inventory.json"
        report = json.loads(baseline.read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "inventory-only")
        self.assertEqual(report["qualification"], "not-run")
        self.assertEqual(report["summary"]["lm_operator_class_count"], 53)
        self.assertEqual(report["summary"]["profile_count"], 53)
        self.assertEqual(report["summary"]["model_directory_count"], 25)
        self.assertEqual(report["summary"]["operators_missing_from_profile"], [])
        self.assertEqual(report["summary"]["unresolved_ops_symbols"], [])
        self.assertEqual(
            set(report["summary"]["configuration_types"]),
            {"Config", "GemmConfig", "TopkSoftmaxConfig", "FlashAttnWithKvcacheConfig"},
        )
        for form in ("submit", "Call", "Make", "CanMake"):
            self.assertGreater(report["summary"]["call_form_counts"][form], 0)
        self.assertTrue(
            all(
                r["line"] > 0 and r["path"] and r["source"]
                for r in report["references"]
            )
        )

    def test_local_pinned_source_rescan_matches_baseline_when_available(self):
        repo = Path(__file__).resolve().parents[1]
        sources = repo / ".cache/sources"
        lock = repo / "baseline/stack.lock.json"
        baseline = repo / "baseline/lm-inventory.json"
        if not sources.is_dir() or not lock.is_file() or not baseline.is_file():
            self.skipTest(
                "offline source cache unavailable; acquisition is a separate step"
            )
        report = collect_inventory(sources, lock)
        self.assertEqual(report, json.loads(baseline.read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()
