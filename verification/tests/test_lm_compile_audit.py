import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conformance.lm_compile_audit import audit

SDK = "/owned/candidate/sdk"


def command(target, i):
    return f"/usr/bin/g++ -c -O3 -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=0 -I{SDK}/include -o build/.objs/{target}/{i}.o csrc/{target}/{i}.cc"


def log(rows, count, repeats=0):
    stats = {
        "cache hit": repeats,
        "cache miss": count,
        "new cached files": count,
        "remote cache hit": 0,
        "compile fallback count": 0,
        "preprocess failed": 0,
    }
    return "\n".join(rows + [f"{k}: {v}" for k, v in stats.items()])


class CompilationAuditTests(unittest.TestCase):
    def setUp(self):
        self.runtime = [command("infinilm_runtime", i) for i in range(12)]
        self.extension = [command("_infinilm", i) for i in range(127)]
        self.reference = {
            "infinilm_runtime": log(self.runtime, 12),
            "_infinilm": log(self.extension, 127),
        }
        self.actual = copy.deepcopy(self.reference)
        self.actual["_infinilm"] = log(self.runtime[:2] + self.extension, 127, 2)

    def test_exact_dependency_repeats_preserve_139_fresh_units(self):
        result = audit(self.actual, self.reference, SDK)
        self.assertEqual(result["fresh_compilation_misses"], 139)
        self.assertEqual(len(result["compile_units"]["_infinilm"]), 127)
        self.assertEqual(len(result["identical_intra_build_runtime_repeats"]), 2)

    def test_original_no_repeat_case(self):
        self.assertEqual(
            audit(self.reference, self.reference, SDK)["fresh_compilation_misses"], 139
        )

    def test_sdk_prefix_does_not_require_sdk_basename(self):
        prefix = "/opt/infiniops-next"
        actual = {k: v.replace(SDK, prefix) for k, v in self.actual.items()}
        self.assertEqual(
            audit(actual, self.reference, prefix)["fresh_compilation_misses"], 139
        )

    def test_changed_dependency_flags_and_object_fail(self):
        for old, new in [("-O3", "-O2"), ("/infinilm_runtime/0.o", "/other/0.o")]:
            with self.subTest(new=new):
                actual = copy.deepcopy(self.actual)
                actual["_infinilm"] = actual["_infinilm"].replace(old, new, 1)
                with self.assertRaises(ValueError):
                    audit(actual, self.reference, SDK)

    def test_wrong_or_additional_sdk_fails(self):
        for replacement in [
            "-I/old/sdk/include",
            f"-I{SDK}/include -I/old/sdk/include",
        ]:
            actual = copy.deepcopy(self.actual)
            actual["_infinilm"] = actual["_infinilm"].replace(
                f"-I{SDK}/include", replacement, 1
            )
            with self.assertRaises(ValueError):
                audit(actual, self.reference, SDK)

    def test_missing_or_duplicate_owned_unit_fails(self):
        for rows in [self.extension[:-1], self.extension + [self.extension[0]]]:
            actual = copy.deepcopy(self.actual)
            actual["_infinilm"] = log(self.runtime[:2] + rows, 127, 2)
            with self.assertRaises(ValueError):
                audit(actual, self.reference, SDK)

    def test_counter_mismatch_or_remote_reuse_fails(self):
        for old, new in [
            ("cache hit: 2", "cache hit: 1"),
            ("cache miss: 127", "cache miss: 126"),
            ("remote cache hit: 0", "remote cache hit: 1"),
        ]:
            actual = copy.deepcopy(self.actual)
            actual["_infinilm"] = actual["_infinilm"].replace(old, new)
            with self.assertRaises(ValueError):
                audit(actual, self.reference, SDK)

    def test_stale_initial_runtime_cache_hit_fails(self):
        actual = copy.deepcopy(self.actual)
        actual["infinilm_runtime"] = actual["infinilm_runtime"].replace(
            "cache hit: 0", "cache hit: 1", 1
        )
        with self.assertRaises(ValueError):
            audit(actual, self.reference, SDK)


if __name__ == "__main__":
    unittest.main()
