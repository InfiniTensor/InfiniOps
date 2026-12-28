"""Compile and run a genuine typed CPU runner outside the product build."""
from pathlib import Path
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import generate_contracts
import generate_suites
import runner_codegen
import dtype_variants


class TestRunner(unittest.TestCase):
    def test_tensor_fixture_with_session_dtype_probes(self):
        contract = ROOT / "contracts/reduction/argmax.json"
        suite = ROOT / "suites/reduction/argmax.json"
        data = generate_suites.read_suite(suite)
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            generate_suites.generate([contract], [suite], out / "suite.cc", out / "installed",
                                     nvidia_count_output=out / "count", runner_output_dir=out)
            self.assertEqual(int((out / "count").read_text()), 2)
            self.assertEqual(generate_suites.read_suite(out / "installed/argmax.json"), data)
            source = (out / "infiniops_runner_cases_0.cc").read_text()
            for case in data["session_cases"]:
                digest = runner_codegen.canonical_case_hash(data["contract"], case)
                row, = [line for line in source.splitlines() if digest in line]
                self.assertIn('"session"', row)
                self.assertTrue(row.endswith("false, false, true});"))
            self.assertIn("1.0000000000002274", source)
            extra = data["session_cases"]
            for bad in ([], [data["cases"][0]], [dict(extra[1], attributes={"wrong": 0})],
                        [dict(extra[0], input=dict(extra[0]["input"], dtype="uint8"))]):
                fixture = out / "bad.json"
                fixture.write_text(json.dumps(dict(data, session_cases=bad)))
                with self.assertRaises(ValueError):
                    generate_suites.generate([contract], [fixture], None)

    def test_runner_registration_in_sibling_directories(self):
        cmake = shutil.which("cmake")
        if not cmake:
            self.skipTest("CMake required")
        module = (ROOT / "testing/InfiniOpsTesting.cmake").as_posix()
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            (out / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.18)\n"
                "project(RunnerScopes LANGUAGES CXX)\n"
                "add_library(InfiniOps::infiniops UNKNOWN IMPORTED)\n"
                'set_property(TARGET InfiniOps::infiniops PROPERTY IMPORTED_LOCATION "${CMAKE_COMMAND}")\n'
                "add_library(mock_toolkit INTERFACE)\n"
                "add_subdirectory(first)\n"
                "add_subdirectory(second)\n",
                encoding="utf-8",
            )
            for name in ("first", "second"):
                (out / name).mkdir()
            (out / "first/CMakeLists.txt").write_text(f'include("{module}")\n', encoding="utf-8")
            (out / "second/CMakeLists.txt").write_text(
                f'include("{module}")\n'
                "infiniops_register_test_runner(ID second DEVICE cpu "
                "HEADER infini/ops/testing/runner.h "
                "FACTORY infini::ops::testing::make_cpu_session "
                "TARGET infiniops_test_cpu FORMATS tensor_cases)\n"
                "infiniops_add_cuda_style_test_runner(ID mock DEVICE iluvatar RUNTIME_TARGET mock_toolkit)\n"
                "infiniops_add_test_runner(runner RUNNERS second mock "
                f'CONTRACTS "{(ROOT / "contracts/arithmetic/add.json").as_posix()}" '
                f'SUITES "{(ROOT / "suites/arithmetic/add.json").as_posix()}")\n'
                'get_property(inputs DIRECTORY PROPERTY CMAKE_CONFIGURE_DEPENDS)\n'
                'if(NOT inputs MATCHES "/generate_contracts[.]py")\n'
                '  message(FATAL_ERROR "missing contract generator dependency")\n'
                "endif()\n"
                "add_library(check_descriptor OBJECT \n"
                '  "${CMAKE_CURRENT_BINARY_DIR}/runner-generated/runner_descriptors.cc")\n'
                "target_compile_features(check_descriptor PRIVATE cxx_std_17)\n"
                "target_include_directories(check_descriptor PRIVATE \n"
                '  "${PROJECT_SOURCE_DIR}/stub" "${CMAKE_CURRENT_BINARY_DIR}")\n',
                encoding="utf-8",
            )
            header = out / "stub/infini/ops/testing/runner.h"
            header.parent.mkdir(parents=True)
            header.write_text(
                "#pragma once\n#include <memory>\n#include <string>\n#include <vector>\n"
                "namespace infini::ops {\n"
                "struct Device { enum class Type { kCpu, kIluvatar }; };\n"
                "namespace testing {\n"
                "struct Session {};\nstd::unique_ptr<Session> make_cpu_session(int);\n"
                "struct RunnerDescriptor { const char *id, *device, *header;\n"
                "  std::unique_ptr<Session> (*factory)(int); const char *target;\n"
                "  std::vector<std::string> formats; Device::Type type; };\n"
                "} }\n",
                encoding="utf-8",
            )
            result = subprocess.run(
                [cmake, "-S", str(out), "-B", str(out / "build")],
                text=True, capture_output=True, timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            result = subprocess.run(
                [cmake, "--build", str(out / "build"), "--target", "check_descriptor"],
                text=True, capture_output=True, timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertFalse((out / "build/second/runner-generated/legacy_unused.cc").exists())
            descriptors = (out / "build/second/runner-generated/runner_descriptors.cc").read_text()
            self.assertIn('{"second","cpu"', descriptors)
            self.assertIn('{"mock","iluvatar"', descriptors)

    def test_short_rule_is_the_same_contract(self):
        path = ROOT / "examples/source_package/contracts/arithmetic/square.json"
        short = json.loads(path.read_text())
        spec = {k: v for k, v in short.items() if k != "elementwise"}
        spec.update(cpp_name="Square", functional_name="square", overload="Tensor.out",
                    tensors=[{"name": "input", "access": "read"}, {"name": "out", "access": "write"}],
                    attributes=[], devices=["any"], strides="nonnegative", output_aliasing="disjoint",
                    rule="unary_pointwise_v1")
        self.assertEqual(generate_contracts.read_contract(path), generate_contracts.expand_rule(spec))
        with tempfile.TemporaryDirectory() as temp:
            other = Path(temp) / "binary.json"
            other.write_text(json.dumps(dict(short, elementwise="binary", id="example.my_product")))
            binary = generate_contracts.read_contract(other)
            self.assertEqual(binary["cpp_name"], "MyProduct")
            self.assertEqual(binary["overload"], "Tensor.Tensor.out")
            self.assertEqual([t["name"] for t in binary["tensors"]], ["input", "other", "out"])
            self.assertEqual(binary["rule"]["symbol"], "infini::ops::rules::binary_pointwise")
            for invalid in ({"elementwise": "typographical_error"}, {"rule": "mul_v1"},
                            {"tensors": []}, {"attributes": []}, {"invocation": []},
                            {"output_aliasing": "overlap_with_input_snapshot"}, {"dtypes": []}):
                other.write_text(json.dumps({**short, **invalid}))
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    generate_contracts.read_contract(other)

    def test_semantic_hash_and_custom_component_boundary(self):
        contract = ROOT / "contracts/arithmetic/add.json"
        spec = generate_contracts.load_catalog([contract])[0]
        suite = json.loads((ROOT / "suites/arithmetic/add.json").read_text())
        key, case = suite["contract"], suite["cases"][0]
        original = runner_codegen.canonical_case_hash(key, case)
        changed = copy.deepcopy(case)
        changed["out"]["expected"][0] += 1
        self.assertNotEqual(original, runner_codegen.canonical_case_hash(key, changed))
        component = {"header": "infini/ops/testing/cpu_tensor_cases.h", "fixture": "testing::TensorCases",
                     "runner": "testing::run_cpu_tensor_cases", "device": "cpu", "format": "tensor_cases"}
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            for body in ("/* implementation one */", "/* implementation two */"):
                runner_codegen.emit_runner_sources(out, {key: spec}, {key: [case]}, {key: suite["component"]}, {}, lambda *a, **kw: body)
                text = (out / "infiniops_runner_cases_0.cc").read_text()
                self.assertIn(original, text)
                self.assertIn(body, text)
            custom = {**component, "context_setup": "testing::unknown_setup"}
            runner_codegen.emit_runner_sources(out, {key: spec}, {key: [case]}, {key: custom}, {}, lambda *a, **kw: self.fail("custom adapter was projected"))
            text = (out / "infiniops_runner_cases_0.cc").read_text()
            self.assertIn('"custom", {}', text)
            self.assertIn(original, text)

    def test_standard_tensor_driver_uses_sessions_only_for_known_schema(self):
        contract = ROOT / "contracts/arithmetic/add.json"
        data = json.loads((ROOT / "suites/arithmetic/add.json").read_text())
        # These cases require the standard tensor adapter, unlike the opaque test driver.
        data.pop("session_cases", None)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            fixture = out / "fixture.json"
            for driver, portable in (("cuda_style.tensor", False), ("example.tensor", False),
                                     ("example.tensor", True)):
                data.pop("component", None)
                data.pop("oracle", None)
                data["external_driver"] = driver
                if portable:
                    data["component"] = {"format": "tensor_cases"}
                fixture.write_text(json.dumps(data))
                generate_suites.generate([contract], [fixture], None, runner_output_dir=out)
                source = (out / "infiniops_runner_cases_0.cc").read_text()
                if portable:
                    spec = generate_contracts.read_contract(contract)
                    extra = dtype_variants.additional_cases(spec, data["cases"])
                    self.assertEqual(source.count("run_contract_case<contracts::Add>"),
                                     len(data["cases"]) + len(extra) + len(data.get("shared_cases", [])))
                    self.assertNotIn('"external_driver"', source)
                else:
                    self.assertIn('"external_driver", {}', source)
                    # Explicit shared cases stay executable even with an opaque base adapter.
                    self.assertEqual(source.count("run_contract_case<contracts::Add>"),
                                     len(data.get("shared_cases", [])))

    def test_external_cpu_runner_and_cli_failures(self):
        compiler = shutil.which("g++") or shutil.which("clang++")
        rt = Path(os.environ.get("INFINIOPS_TEST_RT_SOURCE", "")) / "src"
        prefix = Path(os.environ.get("INFINIOPS_TEST_RT_PREFIX", "")) / "include"
        if (not compiler or not os.environ.get("INFINIOPS_TEST_RT_SOURCE")
                or not os.environ.get("INFINIOPS_TEST_RT_PREFIX")
                or not (rt / "tensor_view.cc").is_file() or not prefix.is_dir()):
            if os.environ.get("INFINIOPS_TEST_REQUIRE_RT") == "1":
                self.fail("C++17 compiler and explicit InfiniRT source/installation required")
            self.skipTest("C++17 compiler and explicit InfiniRT source/installation required")
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            contract = ROOT / "contracts/arithmetic/add.json"
            generate_contracts.generate(contract, out / "infini/ops/contracts")
            suite = ROOT / "suites/arithmetic/add.json"
            data = json.loads(suite.read_text())
            base_cases = data["cases"]
            shared = data.get("shared_cases", [])
            domain = data.get("session_cases", [])
            mandatory_ids = {data["contract"] + "/" + c["name"] for c in base_cases + shared}
            all_cases = base_cases + shared + domain
            positives = [c for c in all_cases if not c.get("expect_reject")]
            discovered_ids = mandatory_ids | {"other-origin", "portable"}
            probes = dtype_variants.additional_cases(generate_contracts.read_contract(contract),
                                                      base_cases + domain, shared_cases=shared)
            generate_suites.generate([contract], [suite], None, runner_output_dir=out)
            stub = out / "assembly.cc"
            stub.write_text('''#include <infini/ops/testing/runner.h>
#include <cstring>
#include <cstdlib>
#include <infini/ops/contracts/add.h>
#undef INFINIOPS_IMPLEMENTATION
#define INFINIOPS_IMPLEMENTATION(role, impl)
#include "''' + (ROOT / "providers/cpu/native/add/add.cc").as_posix() + '''"
namespace {
int preparations = 0, executions = 0;
class CountedKernel : public infini::ops::sdk::Kernel<infini::ops::contracts::Add> {
 std::unique_ptr<infini::ops::sdk::Kernel<infini::ops::contracts::Add>> inner_;
public:
 explicit CountedKernel(decltype(inner_) inner) : inner_(std::move(inner)) {}
 void execute(const infini::ops::Context& ctx, const infini::ops::contracts::Add::Args& args,
              const infini::ops::contracts::Add::Attrs& attrs) override {
  if(preparations != executions + 1) throw std::logic_error("duplicate preparation for one submission");
  inner_->execute(ctx,args,attrs); ++executions;
 }
};
class TrackingSession : public infini::ops::testing::Session {
public:
 int live = 0, syncs = 0;
 infini::ops::Device device() const override { return infini::ops::Device(infini::ops::Device::Type::kCpu); }
 void* stream() const override { return nullptr; }
 std::shared_ptr<void> allocate(std::size_t n) override { ++live; return {::operator new(n ? n : 1), [this](void* p) { --live; ::operator delete(p); }}; }
 void upload(void* d, const void* s, std::size_t n) override { std::memcpy(d,s,n); }
 void download(void* d, const void* s, std::size_t n) override { std::memcpy(d,s,n); }
 void synchronize() override { ++syncs; }
};
void verify_lifetime() {
 TrackingSession session;
 try {
  session.run(infini::ops::testing::TensorCases{{{1}, {1}, {1}, {}}}, 0,
   [&](const auto&, int) { auto ctx=session.context(); auto lease=ctx.acquire_workspace(16);
    if(session.live != 2) throw std::logic_error("retention missing");
    throw std::runtime_error("expected submission failure"); });
 } catch(const std::runtime_error& error) {
  if(std::string(error.what()) != "expected submission failure") throw;
 }
 if(session.live != 0 || session.syncs == 0) throw std::logic_error("exception cleanup failed");
}
}
namespace infini::ops::sdk {
const Registry& global_registry() {
  static const auto registry = [] { auto r = std::make_unique<Registry>();
    verify_lifetime();
    Provider<contracts::Add> observed{
      "cpu.native.add", contracts::Add::hash,
      [](const Context&,const Contract::Args&,const Contract::Attrs&){return Support::Yes();},
      [](const Context&,const Contract::Args& a,const Contract::Attrs&){return std::make_unique<AddPlan>(a);},
      Device::Type::kCpu};
    auto reject=observed; auto prepare=observed.prepare;
    observed.prepare=[prepare](const Context& ctx,const contracts::Add::Args& args,const contracts::Add::Attrs& attrs) {
      ++preparations; return std::make_unique<CountedKernel>(prepare(ctx,args,attrs));
    };
    r->add(std::move(observed)); reject.id="reject";
    reject.supports=[](const Context&,const contracts::Add::Args& args,const contracts::Add::Attrs&) {
      if (std::getenv("RUNNER_TEST_REJECT_ALL") || args.input.ndim() != 2 || args.input.size(0) != 2 || args.other.ndim() != 1)
        return Support::No("domain.shape: test domain rejection");
      return Support::Yes();
    };
    r->add(std::move(reject));
    if (!std::getenv("RUNNER_TEST_EXPLICIT_ONLY")) r->set_default<contracts::Add>("cpu.native.add");
    r->freeze(); return r; }();
  return *registry;
}}
void infiniops_adapt_test_cases(std::vector<infini::ops::testing::SuiteCase>& cases) {
 if(std::getenv("RUNNER_TEST_DISCOVERY")) {
  // The fixture registers both test implementations only for the CPU.
  const auto &query = cases.front().providers;
  if(!query || !query(infini::ops::sdk::global_registry(), static_cast<infini::ops::Device::Type>(-1)).empty())
    throw std::runtime_error("discovery widened the contract device domain");
  auto portable = cases.front();
  portable.id = "portable";
  portable.source_device = "session";
  cases.push_back(portable);
  portable.id = "other-origin";
  portable.source_device = "nvidia";
  cases.push_back(portable);
  portable.id = "another-device";
  portable.providers = [](const auto&, auto) { return std::vector<std::string>{}; };
  cases.push_back(portable);
  portable.id = "absent-on-origin";
  portable.source_device = "cpu";
  cases.push_back(portable);
 }
 if(std::getenv("RUNNER_TEST_PUBLIC_MISS")) {
  auto original = cases.front().invoke;
  cases.front().invoke=[original](const auto& registry, auto& session, const auto& options) {
    if (options.functional_default) throw infini::ops::testing::NotQualified("public miss");
    original(registry, session, options);
  };
 }
 if(std::getenv("RUNNER_TEST_MISMATCH_ID")) {
  cases[0].invoke=[](const auto&, auto& session, const auto&) { session.record_provider("another"); };
 }
 if(std::getenv("RUNNER_TEST_UNSUPPORTED")) cases.push_back({"external", "external_driver", {}, "cpu", "fixture"});
 if(std::getenv("RUNNER_TEST_EXTERNAL_CATALOG")) cases.push_back({"external", "external_driver", {}, "cpu", "fixture", {}, false});
 if(std::getenv("RUNNER_TEST_DTYPE")) {
  auto probe = cases.front();
  auto rejection = probe;
  rejection.id = "expected_failure";
  rejection.rejection = true;
  rejection.invoke=[](const auto&, auto&, const auto&) {};
  cases.push_back(rejection);
  probe.id = "authored";
  probe.domain_case = true;
  if (std::getenv("RUNNER_TEST_BAD_DOMAIN"))
    probe.invoke=[](const auto& registry, auto& session, const auto& options) {
      using namespace infini::ops;
      using C = contracts::Add;
      float storage[8]{};
      auto tensor = [&](int offset, std::size_t length) {
        return Tensor(storage + offset, {length}, DataType::kFloat32, session.device());
      };
      C::Args args{tensor(0, 2), tensor(2, 2), tensor(4, 3)};
      testing::run_contract_case<C>(registry, session, options, args, C::Attrs{}, [](const auto&){});
    };
  cases.push_back(probe);
  probe.domain_case = false;
  probe.id = "wide";
  probe.dtype_probe = true;
  if (std::getenv("RUNNER_TEST_REJECT_ALL"))
    probe.invoke=[](const auto&, auto& session, const auto& options) {
      session.record_provider(options.provider);
    };
  cases.push_back(probe);
  probe.id = "unsupported_dtype";
  probe.invoke=[](const auto&, auto&, const auto&) {
    throw infini::ops::testing::NotQualified("unavailable dtype");
  };
  cases.push_back(probe);
 }
 if(std::getenv("RUNNER_TEST_UNQUALIFIED_CASE")) {
  cases.push_back({"unqualified", "tensor_cases", [](const auto&, auto&, const auto&) {
   throw infini::ops::testing::NotQualified("fixture has no qualified provider");
  }, "cpu", "fixture"});
 }
}
void infiniops_select_test_cases(std::vector<infini::ops::testing::SuiteCase>&) {}
std::vector<std::pair<std::string,std::string>> infiniops_test_aliases() { return {{"cuda","nvidia"}}; }
std::vector<std::string> infiniops_test_devices() { return {"cpu", "nvidia"}; }
std::vector<infini::ops::testing::RunnerDescriptor> infiniops_test_runners() {
  if(std::getenv("RUNNER_TEST_MISMATCH")) return {{"cpu", "cpu", "runner.h",
    &infini::ops::testing::make_cpu_session, "cpu", {"tensor_cases"}, static_cast<infini::ops::Device::Type>(-1)}};
  return {{"cpu", "cpu", "infini/ops/testing/runner.h", &infini::ops::testing::make_cpu_session,
           "cpu", {"tensor_cases"}, infini::ops::Device::Type::kCpu}};
}
''')
            executable = out / "external-runner.exe"
            sources = [out / "runner_main.cc", *out.glob("infiniops_runner_cases_*.cc"), stub,
                       ROOT / "testing/runner.cc", ROOT / "testing/cpu/session.cc",
                       ROOT / "src/runtime.cc", rt / "tensor_view.cc"]
            command = [compiler, "-std=c++17", "-pedantic-errors", "-pthread", "-DINFINIOPS_BUILDING_LIBRARY=1"]
            command += ["-I" + str(p) for p in (out, ROOT / "include", prefix, rt)]
            result = subprocess.run([*command, *map(str, sources), "-o", str(executable)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            for args, expected, diagnostic in [
                ([], 0, "PASS device=cpu"),
                (["--provider", "cpu.native.add"], 0, "PASS"),
                (["--provider", "missing"], 2, "provider_missing"),
                (["--provider", "reject"], 2, "domain_rejected"),
                (["--provider", "reject", "--case", "infini.add@2:Tensor.Tensor.alpha.out/broadcast"], 0, "PASS"),
                (["--nvidia"], 2, "runner_not_compiled"),
                (["--device", "cuda"], 2, "runner_not_compiled"),
                (["--device", "bogus"], 2, "unknown_device"),
                (["--case", "missing"], 2, "case_not_selected: missing"),
                (["--case", "infini.add@2:Tensor.Tensor.alpha.out/signed_alpha",
                  "--case", "missing"], 2, "case_not_selected: missing"),
                (["--device-index", "1"], 2, "runtime_unavailable"),
            ]:
                result = subprocess.run([str(executable), *args], capture_output=True, text=True)
                self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
                self.assertIn(diagnostic, result.stdout + result.stderr)
                if expected == 0:
                    reports = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
                    reports = [r for r in reports if r.get("status") == "pass"]
                    self.assertTrue(reports)
                    self.assertTrue(all(len(r["case_hash"]) == 64 and r["device"] == "cpu" for r in reports))
                    expected_pairs = []
                    for case in positives:
                        key = data["contract"] + "/" + case["name"]
                        if "--case" in args and key != args[args.index("--case") + 1]:
                            continue
                        providers = [args[1]] if args else ["policy_default", "cpu.native.add"]
                        # Match the shape predicate of the restricted test provider.
                        shape = case["input"]["shape"]
                        if not args and len(shape) == 2 and shape[0] == 2 and len(case["other"]["shape"]) == 1:
                            providers.append("reject")
                        expected_pairs.extend((key, p) for p in providers)
                    self.assertCountEqual([(r["case"], r["provider"]) for r in reports], expected_pairs)
                    if not args:
                        self.assertIn('"status":"not_qualified"', result.stdout)
                        self.assertEqual({r["entry"] for r in reports}, {"provider", "functional_default"})
            strict = subprocess.run([str(executable), "--require-public", "--public-dtype-probes"],
                                    env={**os.environ, "RUNNER_TEST_DTYPE": "1"},
                                    capture_output=True, text=True)
            self.assertEqual(strict.returncode, 0, strict.stdout + strict.stderr)
            rows = [json.loads(line) for line in strict.stdout.splitlines() if line.startswith("{")]
            self.assertTrue(all(case["public_required"] for case in rows[0]["required_selected"]))
            self.assertEqual(rows[-1]["public_invocations"], sum(
                row.get("entry") == "functional_default" and row["status"] in ("pass", "expected_rejection")
                for row in rows))
            misses = [r for r in rows if r.get("status") == "not_qualified"]
            self.assertTrue(all(r["phase"] == "qualification" for r in misses))
            self.assertTrue(any(r["entry"] == "functional_default" and r["case"] == "unsupported_dtype"
                                and r["reason_code"] == "default_domain" for r in misses))
            self.assertTrue(any(r["reason_code"] == "domain.shape" and r["bindings"]
                                and r["bindings"][0]["name"] == "input" for r in misses))
            for variable, flags in [("RUNNER_TEST_PUBLIC_MISS", []),
                                    ("RUNNER_TEST_EXPLICIT_ONLY", ["--require-public"])]:
                result = subprocess.run([str(executable), *flags],
                                        env={**os.environ, variable: "1"}, capture_output=True, text=True)
                self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
                self.assertIn("required_public_not_executed", result.stderr)
                self.assertNotIn("DEVELOPMENT_PASS", result.stdout)
            profile = subprocess.run([str(executable), "--profile-native", "--provider", "cpu.native.add"],
                                     capture_output=True, text=True)
            self.assertEqual(profile.returncode, 0, profile.stdout + profile.stderr)
            timed = [json.loads(line) for line in profile.stdout.splitlines() if '"synchronized_call_us"' in line]
            self.assertEqual(len(timed), len(positives))
            for row in timed:
                self.assertEqual(len(row["synchronized_call_us"]), 7)
                self.assertTrue(all(x >= 0 for x in row["synchronized_call_us"]))
            both = subprocess.run([str(executable), "--profile-functional", "--profile-native"],
                                  capture_output=True, text=True)
            self.assertEqual(both.returncode, 0, both.stdout + both.stderr)
            timed = [json.loads(line) for line in both.stdout.splitlines() if '"synchronized_' in line]
            direct = [row for row in timed if "synchronized_functional_us" in row]
            self.assertEqual(len(direct), len(positives))
            for row in direct:
                self.assertEqual(row["entry"], "functional_default")
                self.assertEqual(row["status"], "pass")
                self.assertNotIn("synchronized_call_us", row)
                self.assertEqual(len(row["synchronized_functional_us"]), 7)
            for flags in (["--provider", "cpu.native.add"], ["--check-contracts"], ["--list-providers"]):
                invalid = subprocess.run([str(executable), "--profile-functional", *flags],
                                         capture_output=True, text=True)
                self.assertNotEqual(invalid.returncode, 0)
                self.assertIn("--profile-functional requires", invalid.stderr)
            checked = subprocess.run([str(executable), "--check-contracts"], capture_output=True, text=True)
            self.assertEqual(checked.returncode, 0, checked.stderr)
            self.assertIn(f"positive={len(positives)} negative={len(all_cases)-len(positives)} failures=0",
                          checked.stdout)
            for flags, reason in [([], "explicit_stream_required"),
                                  (["--check-contracts"], "requires device execution"),
                                  (["--list-providers"], "requires device execution")]:
                result = subprocess.run([str(executable), "--require-explicit-stream", *flags],
                                        capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(reason, result.stderr)
            for variable, status, diagnostic in [
                ("RUNNER_TEST_REJECT_ALL", 3, "required_provider_not_executed: infini.add@2:Tensor.Tensor.alpha.out reject"),
                ("RUNNER_TEST_MISMATCH", 2, "runner_device_mismatch"),
                ("RUNNER_TEST_MISMATCH_ID", 2, "provider_mismatch"),
                ("RUNNER_TEST_UNSUPPORTED", 3, "INCOMPLETE"),
                ("RUNNER_TEST_UNQUALIFIED_CASE", 3, "required_case_not_executed: unqualified"),
            ]:
                result = subprocess.run([str(executable)], env={**os.environ, variable: "1"}, capture_output=True, text=True)
                self.assertEqual(result.returncode, status, result.stdout + result.stderr)
                self.assertIn(diagnostic, result.stdout + result.stderr)
                self.assertNotIn("PASS device=", result.stdout)
            for args, status in [([], 0), (["--case", "absent-on-origin"], 2)]:
                result = subprocess.run([str(executable), *args], env={**os.environ, "RUNNER_TEST_DISCOVERY": "1"},
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, status, result.stdout + result.stderr)
                if status:
                    self.assertIn("required_case_not_executed: absent-on-origin", result.stderr)
                else:
                    self.assertEqual(json.loads(result.stdout.splitlines()[0])["selected_cases"], len(discovered_ids) + len(domain))
            for flag, code, message in [
                ("RUNNER_TEST_REJECT_ALL", 0, "not_qualified"),
                ("RUNNER_TEST_BAD_DOMAIN", 2, "invalid_domain_case"),
            ]:
                result = subprocess.run([str(executable), "--case", "authored"],
                                        env={**os.environ, "RUNNER_TEST_DTYPE": "1", flag: "1"},
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, code, result.stdout + result.stderr)
                self.assertIn(message, result.stdout + result.stderr)
            # A successful exploratory dtype cannot qualify a provider for
            # which every mandatory case was outside its domain.
            result = subprocess.run([str(executable), "--dtype-coverage"],
                                    env={**os.environ, "RUNNER_TEST_DTYPE": "1", "RUNNER_TEST_REJECT_ALL": "1"},
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
            self.assertIn("required_provider_not_executed", result.stderr)
            for args, status in [([], 0), (["--dtype-coverage"], 0),
                                 (["--case", "unsupported_dtype", "--case", "wide"], 3)]:
                result = subprocess.run([str(executable), *args], env={**os.environ, "RUNNER_TEST_DTYPE": "1"},
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, status, result.stdout + result.stderr)
                if not status:
                    summary = json.loads(result.stdout.splitlines()[-2])
                    self.assertIn('"case":"authored"', result.stdout)
                    self.assertEqual(summary["dtype_cases_passed"], (len(probes) + 1) if args else 0)
                    self.assertEqual(summary["dtype_cases_unqualified"], int(bool(args)))
                else:
                    self.assertIn("required_case_not_executed: unsupported_dtype", result.stderr)
            for discovery in ([], ["--include-registered"]):
                result = subprocess.run([str(executable), "--device", "cpu", *discovery,
                                         "--case", "infini.add@2:Tensor.Tensor.alpha.out/broadcast"],
                                        env={**os.environ, "RUNNER_TEST_DISCOVERY": "1"}, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                cases = json.loads(result.stdout.splitlines()[0])["required_selected"]
                expected = discovered_ids if discovery else {data["contract"] + "/broadcast"}
                self.assertCountEqual([c["case"] for c in cases], expected)
            environment = {**os.environ, "RUNNER_TEST_EXTERNAL_CATALOG": "1"}
            result = subprocess.run([str(executable)], env=environment, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            manifest = json.loads(result.stdout.splitlines()[0])
            self.assertEqual(manifest["external_driver_catalog_cases"], 1)
            self.assertEqual(manifest["selected_contracts"], 1)
            self.assertEqual(manifest["selected_cases"], manifest["required_selected_cases"] + len(domain))
            self.assertEqual(manifest["unselected_catalog_cases"], len(probes) + 1)
            result = subprocess.run([str(executable), "--case", "external"], env=environment, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("format_not_supported", result.stderr)
            self.assertNotIn("PASS device=", result.stdout)
            # Exercise the exported C ABI in a normally-exiting host process.
            plugin = out / ("test-runner.dll" if os.name == "nt" else "libtest-runner.so")
            result = subprocess.run([*command, "-shared", "-fPIC", "-DINFINIOPS_TEST_RUNNER_PLUGIN=1", *map(str, sources), "-o", str(plugin)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            bootstrap = ROOT / "examples/external_test_runner/host_bootstrap.py"
            if os.name == "nt":
                # Python's Windows DLL loader deliberately ignores PATH. The
                # test owns its MinGW runtime initialization, like a platform
                # package owns its frozen host bootstrap dependencies.
                wrapper = out / "mingw-bootstrap.py"
                wrapper.write_text("import os, runpy\ncookie=os.add_dll_directory(" + repr(str(Path(compiler).resolve().parent)) + ")\nrunpy.run_path(" + repr(str(bootstrap)) + ", run_name='__main__')\n")
                bootstrap = wrapper
            result = subprocess.run([sys.executable, "-B", str(bootstrap), str(plugin), "--provider", "cpu.native.add"], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("DEVELOPMENT_PASS", result.stdout)
            custom_suite = json.loads((ROOT / "suites/arithmetic/add.json").read_text())
            custom_suite.pop("oracle")
            # The unknown component deliberately has no standard session adapter.
            custom_suite.pop("session_cases", None)
            custom_suite["component"] = {"header": "infini/ops/testing/cpu_tensor_cases.h",
                "fixture": "testing::TensorCases", "runner": "testing::unknown_custom_runner",
                "device": "cpu", "format": "tensor_cases"}
            custom_path = out / "custom-suite.json"
            custom_path.write_text(json.dumps(custom_suite))
            generate_suites.generate([contract], [custom_path], None, runner_output_dir=out)
            result = subprocess.run([*command, *map(str, sources), "-o", str(executable)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            result = subprocess.run([str(executable)], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("format_not_supported", result.stderr)
            self.assertNotIn("PASS device=", result.stdout)




if __name__ == "__main__":
    unittest.main()
