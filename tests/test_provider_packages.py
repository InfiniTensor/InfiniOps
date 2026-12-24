"""Package-level toolchain/dependency setup and automatic source discovery."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "provider_assembler", ROOT / "tools/assemble_providers.py"
)
ASSEMBLER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ASSEMBLER)


class ProviderPackageTests(unittest.TestCase):
    def test_cuda_registration_and_cpp_helpers_are_assembled_once(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cuda = root / "rms.cu"
            helper = root / "helper.cc"
            assembly = root / "assembly.cc"
            count = root / "count"
            cuda.write_text(
                "INFINIOPS_REGISTER_PROVIDER(external_cuda_rms, descriptor)\n"
            )
            helper.write_text("int helper() {return 3;}\n")
            ASSEMBLER.assemble([cuda, helper], assembly, count)
            self.assertEqual(count.read_text(), "1")
            self.assertIn(
                "register_external_cuda_rms(registry)",
                assembly.read_text(),
            )
            outputs = (assembly, count)
            for path in outputs:
                os.utime(path, (1_000_000_000, 1_000_000_000))
            timestamps = [path.stat().st_mtime_ns for path in outputs]
            helper.write_text("int helper() {return 4;}\n")
            ASSEMBLER.assemble([cuda, helper], assembly, count)
            self.assertEqual([path.stat().st_mtime_ns for path in outputs], timestamps)
            cuda.write_text("INFINIOPS_REGISTER_PROVIDER(renamed_cuda_rms, descriptor)\n")
            ASSEMBLER.assemble([cuda, helper], assembly, count)
            self.assertIn("register_renamed_cuda_rms(registry)", assembly.read_text())
            self.assertEqual(count.stat().st_mtime_ns, timestamps[1])

    def test_registration_skips_inactive_code_and_rejects_ambiguous_guards(self):
        with tempfile.TemporaryDirectory() as directory:
            src = Path(directory) / "probe.cc"
            src.write_text(
                "/*\nINFINIOPS_REGISTER_PROVIDER(comment, other)\n*/\n"
                'auto s = R"tag(\nINFINIOPS_REGISTER_PROVIDER(raw, other)\n)tag";\n'
                "#if 0\n#if VENDOR\nINFINIOPS_REGISTER_PROVIDER(inactive, other)\n#endif\n"
                "#else\nINFINIOPS_REGISTER_PROVIDER_SET /* gap */ (\n  active, factory)\n#endif\n")
            self.assertEqual(ASSEMBLER.registration(src), ("active", True))
            src.write_text("#if VENDOR\nINFINIOPS_REGISTER_PROVIDER(ambiguous, other)\n#endif\n")
            with self.assertRaisesRegex(ValueError, "conditional provider"):
                ASSEMBLER.registration(src)
            src.write_text("INFINIOPS_REGISTER_PROV\\\nIDER(joined, factory)\n")
            self.assertEqual(ASSEMBLER.registration(src), ("joined", False))
            src.write_text("INFINIOPS_REGISTER_PROVIDER (valid, factory)\n")
            self.assertEqual(ASSEMBLER.registration(src), ("valid", False))

    def test_generated_anchors_are_per_source_and_legacy_names_still_work(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = [root / name for name in ("impl_0001.cc", "impl_0002.cc", "old.cc")]
            for source, role in zip(files, ("PRIMARY", "VARIANT")):
                source.write_text(f"INFINIOPS_REGISTER_IMPL_{role}(Impl)")
            files[2].write_text("INFINIOPS_REGISTER_PROVIDER_VARIANT(old, Existing::provider)")
            leaves = {source: ("demo", "hash", "kCpu") for source in files}
            anchors = [(files[0], "leaf_one"), (files[1], "leaf_two")]
            path = root / "generated.cc"
            ASSEMBLER.assemble(files, path, leaves=leaves, leaf_anchors=anchors)
            self.assertIn("register_leaf_one(registry,", path.read_text())
            self.assertIn("register_old(registry,", path.read_text())
            before = path.read_bytes()
            ASSEMBLER.assemble(files[::-1], path, leaves=leaves, leaf_anchors=anchors)
            self.assertEqual(before, path.read_bytes())
            with self.assertRaisesRegex(ValueError, "numbered implementation"):
                ASSEMBLER.assemble(files, path, leaves=leaves)
            with self.assertRaisesRegex(ValueError, "duplicate provider"):
                ASSEMBLER.assemble(files, path, leaves=leaves,
                                   leaf_anchors=[(f, "leaf_same") for f in files])

    def test_published_leaf_keeps_registration_order_and_requires_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old, leaf, added = (root / name for name in ("set.cc", "impl_0001.cc", "impl_0002.cc"))
            old.write_text("INFINIOPS_REGISTER_PROVIDER_SET(group, register_all)")
            leaf.write_text("INFINIOPS_REGISTER_IMPL_PRIMARY(Impl)")
            added.write_text("INFINIOPS_REGISTER_IMPL_VARIANT(Impl)")
            output = root / "assembly.cc"
            anchors = [(leaf, "leaf_existing"), (added, "leaf_new")]
            records = {f: ("test", "digest", "kCpu") for f in (leaf, added)}

            def assemble():
                ASSEMBLER.assemble([added, old, leaf], output, leaves=records,
                                   package_anchors=[(leaf, "existing")], leaf_anchors=anchors)

            assemble()
            code = output.read_text()
            self.assertIn('register_leaf_existing(registry, "test", "digest", Device::Type::kCpu);', code)
            self.assertLess(code.index("register_group(registry);"), code.index("register_existing(registry);"))
            self.assertLess(code.index("register_existing(registry);"), code.index("register_leaf_new(registry,"))
            old.write_text("INFINIOPS_REGISTER_PROVIDER(existing, descriptor)")
            with self.assertRaisesRegex(ValueError, "duplicate provider"):
                assemble()
            old.write_text("INFINIOPS_REGISTER_PROVIDER(group, descriptor)")
            del records[leaf]
            with self.assertRaisesRegex(ValueError, "metadata"):
                assemble()
            leaf.write_text("INFINIOPS_REGISTER_IMPL_VARIANT(Impl)")
            with self.assertRaisesRegex(ValueError, "preserved package anchor"):
                assemble()

    def test_package_registration_ownership_and_collisions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "one.cc", root / "two.cc"
            out, count = root / "assembly.cc", root / "count"
            first.write_text("INFINIOPS_REGISTER_PROVIDER_SET(alpha, ::ns::install)")
            second.write_text("INFINIOPS_REGISTER_PROVIDER_SET(extra, install_extra)")
            ASSEMBLER.assemble([first, second], out, count)
            before = out.read_bytes()
            first.write_text("INFINIOPS_REGISTER_PACKAGE(::ns::install)")

            def assemble(*owners):
                ASSEMBLER.assemble([first, second], out, count, package_sources=owners)

            assemble((first, "alpha"), (second, "alpha"))
            self.assertEqual(out.read_bytes(), before)
            self.assertEqual(count.read_text(), "-1")
            with self.assertRaisesRegex(ValueError, "one package owner"):
                assemble()
            with self.assertRaisesRegex(ValueError, "one package owner"):
                assemble((first, "alpha"), (first, "beta"))
            with self.assertRaisesRegex(ValueError, "invalid package anchor"):
                assemble((first, "bad-id"))
            with self.assertRaisesRegex(ValueError, "duplicate provider"):
                assemble((first, "extra"))
            second.write_text("INFINIOPS_REGISTER_PACKAGE(install)")
            with self.assertRaisesRegex(ValueError, "duplicate provider"):
                assemble((first, "alpha"), (second, "alpha"))
            assemble((first, "alpha"), (second, "beta"))
            self.assertIn("register_beta(registry);", out.read_text())
            second.write_text("INFINIOPS_REGISTER_PACKAGE(extra, install)")
            with self.assertRaisesRegex(ValueError, "package callback"):
                assemble((first, "alpha"), (second, "beta"))

    def test_sibling_directories_attach_one_named_package(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "pkg"
            package.mkdir()
            (package / "provider-package.cmake").write_text(
                'include_guard(GLOBAL)\n'
                f'infiniops_add_provider_package(NAME shared ROOT "{package.as_posix()}" SOURCES one.cc two.cc)\n')
            (package / "one.cc").write_text("INFINIOPS_REGISTER_PROVIDER(one, factory)\n")
            (package / "two.cc").write_text("INFINIOPS_REGISTER_PACKAGE(install)\n")
            (root / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.18)\nproject(Siblings LANGUAGES CXX)\n"
                "add_library(InfiniOps::infiniops INTERFACE IMPORTED)\n"
                "add_library(InfiniOps::ProviderSDK INTERFACE IMPORTED)\n"
                f'include("{(ROOT / "cmake/ProviderPackages.cmake").as_posix()}")\n'
                f'set(InfiniOps_PROVIDER_ASSEMBLER "{(ROOT / "tools/assemble_providers.py").as_posix()}")\n'
                "add_subdirectory(app)\nadd_subdirectory(check)\n"
                "get_target_property(defs infiniops_package_shared COMPILE_DEFINITIONS)\n"
                "if(NOT INFINIOPS_PACKAGE_ANCHOR=register_shared IN_LIST defs)\n"
                "  message(FATAL_ERROR \"Package entry does not match assembly\")\nendif()\n")
            alias = root / "old"
            alias.mkdir()
            (alias / "provider-package.alias").write_text("../pkg\n")
            for name, path in (("app", "pkg"), ("check", "old")):
                folder = root / name
                folder.mkdir()
                (folder / "main.cc").write_text("int main() {}\n")
                (folder / "CMakeLists.txt").write_text(
                    f"add_executable({name} main.cc)\ninfiniops_attach_provider(TARGET {name} ROOT ../{path})\n"
                    "if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.19 AND TARGET check)\n"
                    "  infiniops_attach_provider(TARGET check ROOT ../pkg)\n"
                    "endif()\n")
            build = root / "build"
            self.command(self.configure_command(root, build))
            for name in ("app", "check"):
                assembly = (build / name / (name + "-provider-assembly.cc")).read_text()
                self.assertEqual(assembly.count("register_one(registry);"), 1)
                self.assertEqual(assembly.count("register_shared(registry);"), 1)

    def test_migrated_source_selection_and_anchor(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            native = root / "native"
            shutil.copytree(ROOT / "providers/cpu/native/ops", native / "ops")
            alias = native / "external"
            alias.mkdir()
            (alias / "provider-package.alias").write_text("../avg_pool2d\n")
            # Both old roots resolve to ops/, but each consumer gets its
            # original object only. A third consumer selects both units via the tree.
            (root / "probe.cc").touch()
            index = root / "index.json"
            index.write_text(json.dumps({"contracts": [
                {"path": "spatial/" + name, "key": name, "sha256": "hash-" + name}
                for name in ("avg_pool2d", "max_pool2d")]}))
            (root / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.18)\nproject(Migrated LANGUAGES CXX)\n"
                "add_library(InfiniOps::infiniops INTERFACE IMPORTED)\n"
                "add_library(InfiniOps::ProviderSDK INTERFACE IMPORTED)\n"
                f'include("{(ROOT / "cmake/ProviderPackages.cmake").as_posix()}")\n'
                f'set(InfiniOps_PROVIDER_ASSEMBLER "{(ROOT / "tools/assemble_providers.py").as_posix()}")\n'
                f'set(InfiniOps_CONTRACT_INDEX "{index.as_posix()}")\n'
                'set(InfiniOps_PUBLIC_CONTRACTS spatial/avg_pool2d spatial/max_pool2d)\n'
                'set(INFINIOPS_FILES_cpu_native spatial/avg_pool2d/impl_0001.cc spatial/max_pool2d/impl_0001.cc)\n'
                'foreach(pkg avg_pool2d max_pool2d ops external)\n  add_executable(check_${pkg} probe.cc)\n'
                f'  infiniops_attach_provider(TARGET check_${{pkg}} ROOT "{native.as_posix()}/${{pkg}}")\n'
                'endforeach()\n'
                'get_property(automatic TARGET infiniops_package_cpu_native_avg_pool2d PROPERTY INFINIOPS_SOURCE_DEVICE SET)\n'
                'if(automatic)\n  message(FATAL_ERROR "Unexpected tuning discovery for migrated provider")\nendif()\n')
            build = root / "build"
            self.command(self.configure_command(root, build))
            for selected in ("avg_pool2d", "max_pool2d", "ops", "external"):
                code = (build / f"check_{selected}-provider-assembly.cc").read_text()
                for name in ("avg_pool2d", "max_pool2d"):
                    expected = int(selected in (name, "ops") or (selected == "external" and name == "avg_pool2d"))
                    self.assertEqual(code.count(f"register_cpu_native_{name}(registry);"), expected)
                    self.assertEqual(code.count(f'register_leaf_cpu_native_{name}(registry, "{name}", '
                                                f'"hash-{name}", Device::Type::kCpu);'), expected)
            helper = root / "probe.cc"
            with self.assertRaisesRegex(ValueError, "preserved package anchor"):
                ASSEMBLER.assemble([helper], root / "assembly.cc", package_anchors=[(helper, "old")])

    def test_device_policy_overrides_historical_default_in_either_order(self):
        spec = importlib.util.spec_from_file_location("compiler", ROOT / "tools/generate_contracts.py")
        compiler = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(compiler)
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            contract = ROOT / "contracts/linear_algebra/gemm.json"
            key = compiler.contract_key(compiler.read_contract(contract))
            digest = hashlib.sha256(compiler.canonical_contract(compiler.read_contract(contract)).encode()).hexdigest()
            legacy = ROOT / "providers/ascend/aclnn/gemm/package.json"
            policy = work / "policy.json"
            policy.write_text(json.dumps({"name": "alternate", "defaults": {},
                                          "device_defaults": {"ascend": {key: "vendor.alt"}}}))

            def generate(files):
                compiler.generate_catalog([contract], work / "include", files, work / "catalog.cc")
                return (work / "catalog.cc").read_text()

            self.assertIn("pilot.ascend.gemm.0:" + digest, generate([legacy]))
            first = generate([legacy, policy])
            self.assertEqual(first, generate([policy, legacy]))
            self.assertIn('Device::Type::kAscend, "vendor.alt"', first)
            self.assertNotIn("pilot.ascend", first)
            global_policy = work / "global.json"
            global_policy.write_text(json.dumps({"name": "global", "defaults": {key: "vendor.global"}}))
            for files in ([legacy, global_policy], [global_policy, legacy]):
                result = generate(files)
                self.assertIn('"vendor.global"', result)
                self.assertNotIn("pilot.ascend", result)
                self.assertNotIn("Device::Type::kAscend", result)
            both = generate([policy, global_policy, legacy])
            self.assertIn('"vendor.global"', both)
            self.assertIn('Device::Type::kAscend, "vendor.alt"', both)
            self.assertNotIn("pilot.ascend", both)
            with self.assertRaisesRegex(ValueError, "duplicate device_defaults"):
                generate([policy, policy])
            policy.write_text(policy.read_text().replace("ascend", "unknown_device"))
            with self.assertRaisesRegex(ValueError, "invalid device_defaults"):
                generate([policy])

    def test_recipe_forces_only_assigned_cases_and_discovery_handles_the_rest(self):
        spec = importlib.util.spec_from_file_location("selection", ROOT / "tests/required_suites.py")
        selection = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(selection)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "suites").mkdir()
            records = []
            for name in ("arithmetic/add", "linear_algebra/gemm", "loss/mse", "creation/fill_from_tensor"):
                suite = json.loads((ROOT / "suites" / (name + ".json")).read_text())
                stem = Path(name).name
                records.append(dict(path=name, header=stem + ".h", key=suite["contract"]))
                (output / "suites" / (stem + ".json")).write_text(json.dumps(suite))
            (output / "contract-index.json").write_text(json.dumps({"contracts": records}))
            required = ["nvidia=linear_algebra/gemm", "nvidia=loss/mse"]
            cases = list(selection.selections(output, required))
            self.assertFalse(any(x.startswith("cpu=") for x in cases))
            self.assertEqual(sum(x.startswith("nvidia=infini.gemm@") for x in cases), 3)
            self.assertEqual(len(cases), 4)
            self.assertIn("nvidia=infini.mse@1:Tensor.out/sum", cases)
            both = list(selection.selections(output, required + ["cpu=linear_algebra/gemm"]))
            self.assertEqual(len(both), 7)
            portable = output / "suites/fill_from_tensor.json"
            old = portable.read_text()
            case = json.loads(old)
            case.pop("external_driver")
            case["component"] = {"format": "tensor_cases"}
            portable.write_text(json.dumps(case))
            self.assertEqual(list(selection.selections(output, required)), cases)
            portable.write_text(old)
            # An explicit external case reaches the runner, where absence of its adapter fails.
            self.assertEqual(len(list(selection.selections(output, ["cambricon=creation/fill_from_tensor"]))),
                             len(suite["cases"]))
            with self.assertRaisesRegex(ValueError, "invalid required"):
                list(selection.selections(output, ["nvidia=missing"]))

    def configure_command(self, root, build, *options):
        cmake = os.environ.get("INFINIOPS_TEST_CMAKE") or shutil.which("cmake")
        if not cmake:
            self.skipTest(
                "CMake integration requires INFINIOPS_TEST_CMAKE; required by CTest"
            )
        args = [
            cmake, "-S", str(root), "-B", str(build),
            f"-DPython3_EXECUTABLE={Path(sys.executable).as_posix()}", *options,
        ]
        if compiler := os.environ.get("INFINIOPS_TEST_CXX"):
            args.append("-DCMAKE_CXX_COMPILER=" + compiler.replace("\\", "/"))
        ninja = os.environ.get("INFINIOPS_TEST_NINJA")
        if ninja and Path(ninja).name.lower() in {"ninja", "ninja.exe"}:
            args += ["-G", "Ninja", "-DCMAKE_MAKE_PROGRAM=" + ninja.replace("\\", "/")]
        return args

    def test_common_contracts_and_suites_follow_explicit_and_lm_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            packages = (
                "contracts/arithmetic/add.json",
                "contracts/linear_algebra/gemm.json",
                "contracts/movement/copy.json",
                "suites/arithmetic/add.json",
                "suites/linear_algebra/gemm.json",
                "suites/movement/copy.json",
                "providers/cpu/native/add_v2/add_v2.cc",
                "providers/cpu/native/probe/providers/optional.cc",
                "external/contracts/nested/probe.json",
                "external/suites/nested/probe.json",
            )
            for relative in packages:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            shutil.copyfile(ROOT / "providers/cpu/ProviderSources.cmake",
                            root / "providers/cpu/ProviderSources.cmake")
            entry = "providers/cpu/native/add_v2/provider-package.cmake"
            shutil.copyfile(ROOT / entry, root / entry)
            profile = root / "profiles/infini_lm"
            profile.mkdir(parents=True)
            (profile / "contracts.cmake").write_text(
                "list(APPEND _profile_public_contracts linear_algebra/gemm movement/copy)\n"
            )
            (root / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.18)\nproject(CatalogProbe LANGUAGES CXX)\nadd_library(infiniops_build_settings INTERFACE)\n"
                "set(INFINIOPS_ENABLE_BUILTIN_CPU ON)\n"
                'if(INFINIOPS_ENABLE_LM_COMPAT)\n'
                '  list(APPEND _legacy_contract_profiles infini_lm)\n'
                'endif()\n'
                f'include("{(ROOT / "cmake/ContractProfiles.cmake").as_posix()}")\n'
                f'include("{(ROOT / "cmake/DiscoverPackages.cmake").as_posix()}")\n'
                'file(WRITE "${CMAKE_BINARY_DIR}/contracts.txt" "${_contract_files}")\n'
                'file(WRITE "${CMAKE_BINARY_DIR}/suites.txt" "${_suite_files}")\n'
                'file(WRITE "${CMAKE_BINARY_DIR}/providers.txt" "${_provider_sources}")\n'
            )

            build = root / "build"
            command = self.configure_command(
                root, build, f"-DINFINIOPS_PACKAGE_PATHS={root / 'external'}",
            )
            defaults = {"add.json", "probe.json"}

            def assert_selection(expected):
                for kind in ("contracts", "suites"):
                    selected = (build / f"{kind}.txt").read_text().split(";")
                    self.assertCountEqual([Path(path).name for path in selected], expected)

            self.command(command + ["-DINFINIOPS_ENABLE_LM_COMPAT=OFF"])
            assert_selection(defaults)
            self.assertEqual(Path((build / "providers.txt").read_text()).name, "add_v2.cc")
            self.command(command + [
                f"-DINFINIOPS_PACKAGE_PATHS={root / 'external'};{root / 'providers/cpu/native/probe'}",
            ])
            selected = (build / "providers.txt").read_text().split(";")
            self.assertCountEqual([Path(path).name for path in selected], ["add_v2.cc", "optional.cc"])
            self.command(command + ["-DINFINIOPS_PUBLIC_CONTRACTS=linear_algebra/gemm"])
            assert_selection(defaults | {"gemm.json"})
            self.command(command + ["-DINFINIOPS_CONTRACT_PROFILES=infini_lm"])
            assert_selection(defaults | {"gemm.json", "copy.json"})
            self.assertEqual(Path((build / "providers.txt").read_text()).name, "add_v2.cc")
            self.command(command + ["-DINFINIOPS_ENABLE_LM_COMPAT=ON"])
            assert_selection(defaults | {"gemm.json", "copy.json"})
            self.command(command + ["-DINFINIOPS_CONTRACT_PROFILES="])
            assert_selection(defaults | {"gemm.json", "copy.json"})
            self.command(command + [
                "-DINFINIOPS_ENABLE_LM_COMPAT=OFF", "-DINFINIOPS_PUBLIC_CONTRACTS=",
            ])
            assert_selection(defaults)

            invalid = subprocess.run(
                command + ["-DINFINIOPS_PUBLIC_CONTRACTS=../movement/copy"],
                capture_output=True, text=True, timeout=90,
            )
            self.assertNotEqual(invalid.returncode, 0)
            self.assertIn("Invalid public contract path", invalid.stderr)
            for name, reason in (("../infini_lm", "Invalid public contract profile"),
                                 ("absent", "Selected public contract profile is missing")):
                result = subprocess.run(
                    command + [f"-DINFINIOPS_CONTRACT_PROFILES={name}"],
                    capture_output=True, text=True, timeout=90,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(reason, result.stderr)
            self.command(command + ["-DINFINIOPS_CONTRACT_PROFILES=", "-DINFINIOPS_PUBLIC_CONTRACTS="])
            (root / "suites/movement/copy.json").unlink()
            missing = subprocess.run(
                command + ["-DINFINIOPS_PUBLIC_CONTRACTS=movement/copy"],
                capture_output=True, text=True, timeout=90,
            )
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("Selected public contract needs its declaration and shared suite", missing.stderr)

    def test_builtin_numeric_package_requires_no_openmp_or_duplicate_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("add",):
                for kind in ("contracts", "suites"):
                    path = root / kind / "arithmetic" / (name + ".json")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
            cpu = root / "providers/cpu"
            native = cpu / "native/add_v2"
            native.mkdir(parents=True)
            for name in ("ProviderSources.cmake", "native/add_v2/provider-package.cmake"):
                shutil.copyfile(ROOT / "providers/cpu" / name, cpu / name)
            (native / "add_v2.cc").touch()
            (root / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.18)\nproject(CpuAdd LANGUAGES CXX)\n"
                "add_library(infiniops_build_settings INTERFACE)\n"
                "set(INFINIOPS_ENABLE_BUILTIN_CPU ON)\n"
                "set(CMAKE_DISABLE_FIND_PACKAGE_OpenMP TRUE)\n"
                f'include("{(ROOT / "cmake/DiscoverPackages.cmake").as_posix()}")\n'
                'file(WRITE "${CMAKE_BINARY_DIR}/selected" "${_selected_public_contracts}")\n'
            )
            build = root / "build"
            command = self.configure_command(root, build)
            self.command(command)
            self.assertEqual((build / "selected").read_text(), "arithmetic/add")
            for profile in ("LM_COMPAT", "INFINITENSOR_GENERATED_LEGACY"):
                self.command(command + [f"-DINFINIOPS_ENABLE_{profile}=ON"])
                self.assertEqual((build / "selected").read_text(), "arithmetic/add")
                command.append(f"-DINFINIOPS_ENABLE_{profile}=OFF")
            native.rename(cpu / "omitted")
            missing = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("CPU source package", missing.stderr)

    def test_package_sources_add_remove_and_private_dependency(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package = root / "package"
            (package / "providers").mkdir(parents=True)
            (package / "headers").mkdir()
            (package / "headers/value.h").write_text("#define VALUE 7\n")
            (package / "providers/helper.cc").write_text(
                '#include "value.h"\n#ifndef PACKAGE_DEPENDENCY\n#error package dependency lost\n#endif\n'
                "int package_value() {return VALUE;}\n"
            )
            (root / "main.cc").write_text(
                "int package_value(); int main(){return package_value() == 7 ? 0 : 1;}\n"
            )
            (root / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.18)\nproject(PackageBoundary LANGUAGES CXX)\n"
                "add_library(infiniops_build_settings INTERFACE)\n"
                f'include("{(ROOT / "cmake/ProviderPackages.cmake").as_posix()}")\n'
                "add_library(package_dependency INTERFACE)\n"
                "target_compile_definitions(package_dependency INTERFACE PACKAGE_DEPENDENCY=1)\n"
                f'infiniops_add_provider_package(NAME probe ROOT "{package.as_posix()}" LANGUAGES CXX '
                f'INCLUDE_DIRS "{(package / "headers").as_posix()}" LINK_LIBRARIES package_dependency)\n'
                "add_executable(consumer main.cc)\n"
                "target_link_libraries(consumer PRIVATE infiniops_package_probe)\n"
                "get_target_property(files infiniops_package_probe INFINIOPS_PROVIDER_SOURCES)\n"
                'file(WRITE "${CMAKE_BINARY_DIR}/discovered.txt" "${files}")\n'
            )
            build = root / "build"
            args = self.configure_command(root, build)
            cmake = args[0]
            self.command(args)
            self.command([cmake, "--build", str(build)])
            suffix = ".exe" if os.name == "nt" else ""
            self.command([str(build / ("consumer" + suffix))])
            extension = package / "providers/new_contract_impl.cc"
            extension.write_text("int independent_implementation() { return 1; }\n")
            self.command([cmake, "--build", str(build)])
            self.assertIn(
                extension.resolve(),
                {
                    Path(p).resolve()
                    for p in (build / "discovered.txt").read_text().split(";")
                },
            )
            extension.unlink()
            self.command([cmake, "--build", str(build)])
            self.assertNotIn(
                extension.resolve(),
                {
                    Path(p).resolve()
                    for p in (build / "discovered.txt").read_text().split(";")
                },
            )
            self.command([str(build / ("consumer" + suffix))])
            # A CUDA file may not silently go through the host C++ frontend.
            (package / "providers/undeclared.cu").write_text(
                "__global__ void kernel(){}\n"
            )
            failed = subprocess.run(args, capture_output=True, text=True, timeout=90)
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn(
                "require package LANGUAGES CUDA", failed.stdout + failed.stderr
            )

    def test_named_platform_packages_are_opt_in_and_share_path_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for kind in ("contracts", "suites"):
                for name in ("arithmetic/add", "movement/copy"):
                    path = root / kind / (name + ".json")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
            external = root / "external/providers"
            external.mkdir(parents=True)
            (external / "baseline.cc").touch()
            package = root / "providers/test_device/vendor/pointwise"
            package.mkdir(parents=True)
            (package / "selected.cc").touch()
            (package / "provider-package.cmake").write_text(
                'infiniops_add_provider_package(NAME pointwise ROOT "${CMAKE_CURRENT_LIST_DIR}" '
                'SOURCES selected.cc REQUIRES_CONTRACTS movement/copy)\n'
            )
            (root / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.18)\nproject(PlatformSelection LANGUAGES CXX)\n"
                "add_library(infiniops_build_settings INTERFACE)\n"
                'if(USE_PROFILE)\n  set(_profile_platform_packages test_device/vendor/pointwise)\nendif()\n'
                f'include("{(ROOT / "cmake/ProviderPackages.cmake").as_posix()}")\n'
                f'include("{(ROOT / "cmake/DiscoverPackages.cmake").as_posix()}")\n'
                'file(WRITE "${CMAKE_BINARY_DIR}/providers.txt" "${_provider_sources}")\n'
                'file(WRITE "${CMAKE_BINARY_DIR}/contracts.txt" "${_contract_files}")\n'
                'file(WRITE "${CMAKE_BINARY_DIR}/suites.txt" "${_suite_files}")\n'
            )
            build = root / "build"
            command = self.configure_command(root, build, "-DINFINIOPS_PACKAGE_PATHS=external",
                                             "-DINFINIOPS_PUBLIC_CONTRACTS=arithmetic/add")

            def assert_sources(*names):
                paths = (build / "providers.txt").read_text().split(";")
                self.assertCountEqual([Path(path).name for path in paths], names)
                expected = ["add.json", "copy.json"] if "selected.cc" in names else ["add.json"]
                for kind in ("contracts", "suites"):
                    paths = (build / f"{kind}.txt").read_text().split(";")
                    self.assertCountEqual([Path(path).name for path in paths], expected)

            self.command(command)
            assert_sources("baseline.cc")
            option = "-DINFINIOPS_PLATFORM_PACKAGES=test_device/vendor/pointwise"
            self.command(command + [option, "-DUSE_PROFILE=ON",
                                    "-DINFINIOPS_PACKAGE_PATHS=external;providers/test_device/vendor/./pointwise"])
            assert_sources("baseline.cc", "selected.cc")
            stable = root / "providers/test_device/stable"
            stable.mkdir()
            (stable / "provider-package.alias").write_text("../vendor/pointwise\n")
            self.command(command + ["-DINFINIOPS_PLATFORM_PACKAGES=test_device/stable;test_device/vendor/pointwise"])
            assert_sources("baseline.cc", "selected.cc")
            alias = root / "old entry"
            alias.mkdir()
            marker = alias / "provider-package.alias"
            marker.write_text("../providers/test_device/vendor/pointwise\n")
            (alias / "provider-package.cmake").write_text('message(FATAL_ERROR "Loaded alias wrapper during discovery")\n')
            via_alias = "-DINFINIOPS_PACKAGE_PATHS=external;old entry"
            self.command(command + ["-DINFINIOPS_PLATFORM_PACKAGES=", "-DUSE_PROFILE=OFF", via_alias])
            assert_sources("baseline.cc", "selected.cc")
            self.command(command + [option, via_alias])
            assert_sources("baseline.cc", "selected.cc")
            marker.write_text("../absent\n")
            failed_alias = subprocess.run(command + [option, via_alias], capture_output=True, text=True, timeout=90)
            self.assertNotEqual(failed_alias.returncode, 0)
            self.assertIn("Provider package alias must point directly to a package entry", failed_alias.stderr)
            self.command(command + ["-DINFINIOPS_PLATFORM_PACKAGES=", "-DUSE_PROFILE=ON"])
            assert_sources("baseline.cc", "selected.cc")
            self.command(command + ["-DUSE_PROFILE=OFF"])
            assert_sources("baseline.cc")

            (root / "contracts/arithmetic/add.json").unlink()
            (root / "suites/arithmetic/add.json").unlink()
            self.command(command + [option, "-DINFINIOPS_PUBLIC_CONTRACTS="])
            for kind in ("contracts", "suites"):
                self.assertEqual(Path((build / f"{kind}.txt").read_text()).name, "copy.json")
            for kind in ("contracts", "suites"):
                (root / kind / "arithmetic/add.json").touch()

            (root / "suites/movement/copy.json").unlink()
            missing_suite = subprocess.run(
                command + [option], capture_output=True, text=True, timeout=90,
            )
            self.assertNotEqual(missing_suite.returncode, 0)
            diagnostic = " ".join((missing_suite.stdout + missing_suite.stderr).split())
            self.assertIn("declaration and shared suite: movement/copy", diagnostic)
            self.command(command + ["-DINFINIOPS_PLATFORM_PACKAGES="])
            assert_sources("baseline.cc")

            for name, diagnostic in (
                ("../vendor/pointwise", "Invalid platform provider package ID"),
                ("test_device/vendor/missing", "Selected platform provider package is missing its entry point"),
            ):
                failed = subprocess.run(command + [f"-DINFINIOPS_PLATFORM_PACKAGES={name}"],
                                        capture_output=True, text=True, timeout=90)
                self.assertNotEqual(failed.returncode, 0)
                self.assertIn(diagnostic, failed.stdout + failed.stderr)

    def test_provider_contract_requirements_check_the_installed_sdk(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "provider.cc").touch()
            (root / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.18)\nproject(ContractRequirement LANGUAGES CXX)\n"
                "add_library(InfiniOps::ProviderSDK INTERFACE IMPORTED)\n"
                f'include("{(ROOT / "cmake/ProviderPackages.cmake").as_posix()}")\n'
                'infiniops_add_provider_package(NAME probe ROOT "${PROJECT_SOURCE_DIR}" '
                'SOURCES provider.cc REQUIRES_CONTRACTS ${REQUIRED_CONTRACT})\n'
            )
            command = self.configure_command(root, root / "build")
            for contract, diagnostic in (
                ("../movement/copy", "Invalid public contract path"),
                ("movement/copy", "requires contract movement/copy"),
            ):
                failed = subprocess.run(command + [f"-DREQUIRED_CONTRACT={contract}"],
                                        capture_output=True, text=True, timeout=90)
                self.assertNotEqual(failed.returncode, 0)
                self.assertIn(diagnostic, failed.stdout + failed.stderr)
            self.command(command + ["-DREQUIRED_CONTRACT=movement/copy",
                                    "-DInfiniOps_PUBLIC_CONTRACTS=arithmetic/add;movement/copy"])

    def test_runtime_isolation_uses_source_and_installed_assembly_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rt = root / "rt"
            rt.mkdir()
            (rt / "InfiniRTConfig.cmake").write_text(
                "add_library(InfiniRT::infinirt INTERFACE IMPORTED)\n"
                "foreach(backend IN LISTS RT_BACKEND)\n"
                "  set(InfiniRT_WITH_${backend} ON)\n"
                "endforeach()\n"
            )
            packages = {}
            for name, runtime in (("native", "maca"), ("attention", "maca"), ("dtk", "dtk"), ("cpu", None)):
                package = root / name
                package.mkdir()
                (package / "provider.cc").write_text(
                    f"INFINIOPS_REGISTER_PROVIDER(probe_{name}, descriptor)\n"
                )
                runtime_option = f" CUDA_RUNTIME {runtime}" if runtime else ""
                link_option = ""
                if name == "native":
                    link_option = (
                        'if(PACKAGE_DEPENDENCY)\n'
                        '  set(_fixture_dependency LINK_LIBRARIES "${PACKAGE_DEPENDENCY}")\n'
                        'endif()\n'
                    )
                (package / "provider-package.cmake").write_text(
                    link_option
                    + f'infiniops_add_provider_package(NAME {name} ROOT "${{CMAKE_CURRENT_LIST_DIR}}" '
                    + f"LANGUAGES CXX{runtime_option} SOURCES provider.cc ${{_fixture_dependency}})\n"
                    + "unset(_fixture_dependency)\n"
                )
                packages[name] = package

            def from_source(build, names, rt_backend=""):
                paths = ";".join(packages[name].as_posix() for name in names)
                return self.configure_command(
                    ROOT, root / build, "-DBUILD_TESTING=OFF",
                    f"-DInfiniRT_DIR={rt.as_posix()}", f"-DINFINIOPS_PACKAGE_PATHS={paths}",
                    f"-DRT_BACKEND={rt_backend}",
                )

            self.conflicting_runtimes(from_source("source-conflict", ["native", "dtk"]))
            build = "source-compatible"
            self.command(from_source(build, ["native", "attention"]))
            export, = (root / build / "CMakeFiles" / "Export").glob("*/InfiniOpsTargets.cmake")
            self.assertIn('INFINIOPS_CUDA_RUNTIME "maca"', export.read_text())
            self.assertIn('INTERFACE_INFINIOPS_CUDA_RUNTIME "maca"', export.read_text())
            self.assertIn('COMPATIBLE_INTERFACE_STRING "INFINIOPS_CUDA_RUNTIME"', export.read_text())
            self.command(from_source("source-rt-matching", ["native"], "METAX"))
            self.conflicting_runtimes(from_source("source-rt-conflict", ["dtk"], "NVIDIA"))
            build = "source-rt-only"
            self.command(from_source(build, [], "HYGON"))
            export, = (root / build / "CMakeFiles" / "Export").glob("*/InfiniOpsTargets.cmake")
            self.assertIn('INFINIOPS_CUDA_RUNTIME "dtk"', export.read_text())
            for backends in ("NVIDIA;METAX", "NVIDIA;HYGON", "METAX;HYGON"):
                with self.subTest(rt_only=backends):
                    self.conflicting_runtimes(from_source(
                        "source-rt-only-" + backends.replace(";", "-"), [], backends
                    ))

            # Use the generated package config and the installed helper. This
            # fixture only supplies an imported target and the SDK ABI header
            # so the wiring can be tested without linking a vendor binary.
            sdk = root / "sdk"
            config_dir = sdk / "lib" / "cmake" / "InfiniOps"
            config_dir.mkdir(parents=True)
            header = sdk / "include" / "infini" / "ops" / "abi_config.h"
            header.parent.mkdir(parents=True)
            header.touch()
            for name, source in (
                ("InfiniOpsConfig.cmake", root / build / "InfiniOpsConfig.cmake"),
                ("ProviderPackages.cmake", ROOT / "cmake" / "ProviderPackages.cmake"),
                ("ProviderLeaves.cmake", ROOT / "cmake" / "ProviderLeaves.cmake"),
                ("ProviderLinkInputs.cmake", ROOT / "cmake" / "ProviderLinkInputs.cmake"),
            ):
                shutil.copyfile(source, config_dir / name)
            (config_dir / "InfiniOpsTargets.cmake").write_text(
                "add_library(InfiniOps::infiniops INTERFACE IMPORTED)\n"
                'set_property(TARGET InfiniOps::infiniops PROPERTY INFINIOPS_CUDA_RUNTIME "dtk")\n'
            )
            shutil.copytree(ROOT / "cmake/platforms", config_dir / "platforms")
            sdk_consumer = root / "sdk-consumer"
            sdk_consumer.mkdir()
            (sdk_consumer / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.18)\nproject(InstalledSDK LANGUAGES CXX)\n"
                "find_package(InfiniOps CONFIG REQUIRED)\n"
            )
            for backend, conflict in (("HYGON", False), ("NVIDIA", True), ("METAX", True)):
                with self.subTest(installed_rt=backend):
                    args = self.configure_command(
                        sdk_consumer, root / ("sdk-" + backend),
                        f"-DInfiniOps_DIR={config_dir.as_posix()}", f"-DInfiniRT_DIR={rt.as_posix()}",
                        f"-DRT_BACKEND={backend}",
                    )
                    (self.conflicting_runtimes if conflict else self.command)(args)

            consumer = root / "consumer"
            consumer.mkdir()
            (consumer / "main.cc").write_text("int main(){}\n")
            (consumer / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.18)\nproject(Consumer LANGUAGES CXX)\n"
                "find_package(InfiniRT CONFIG REQUIRED)\n"
                "add_library(InfiniOps::infiniops INTERFACE IMPORTED)\n"
                'set_property(TARGET InfiniOps::infiniops PROPERTY INFINIOPS_CUDA_RUNTIME "${HOST_RUNTIME}")\n'
                "add_library(InfiniOps::ProviderSDK INTERFACE IMPORTED)\n"
                f'include("{(ROOT / "cmake/ProviderPackages.cmake").as_posix()}")\n'
                f'set(InfiniOps_PROVIDER_ASSEMBLER "{(ROOT / "tools/assemble_providers.py").as_posix()}")\n'
                + "".join(f'include("{path.as_posix()}/provider-package.cmake")\n' for path in packages.values())
                + "add_executable(consumer main.cc)\n"
                "if(INDEPENDENT_PACKAGE)\n"
                "  add_library(first STATIC)\n"
                "  add_library(second STATIC)\n"
                "  infiniops_assemble_provider_packages(TARGET first PACKAGES ${SELECTED})\n"
                "  infiniops_assemble_provider_packages(TARGET second PACKAGES ${INDEPENDENT_PACKAGE})\n"
                "  target_link_libraries(consumer PRIVATE first)\n"
                "  if(CPU_LOCAL_ASSEMBLY)\n"
                "    infiniops_assemble_provider_packages(TARGET consumer PACKAGES infiniops_package_cpu)\n"
                "  endif()\n"
                "  if(LINK_TOGETHER)\n"
                "    target_link_libraries(consumer PRIVATE second)\n"
                "  else()\n"
                "    add_executable(other main.cc)\n"
                "    target_link_libraries(other PRIVATE second)\n"
                "  endif()\n"
                "else()\n"
                "  infiniops_assemble_provider_packages(TARGET consumer PACKAGES ${SELECTED})\n"
                "  if(SECOND_ASSEMBLY)\n"
                "    infiniops_assemble_provider_packages(TARGET consumer PACKAGES infiniops_package_dtk)\n"
                "  endif()\n"
                "endif()\n"
            )
            for name, host, rt_backend, selected, conflict in (
                ("installed-compatible", "maca", "METAX", "infiniops_package_native;infiniops_package_attention", False),
                ("installed-host-conflict", "nvidia", "", "infiniops_package_native", True),
                ("installed-package-conflict", "", "", "infiniops_package_native;infiniops_package_dtk", True),
                ("installed-older-sdk-rt-conflict", "", "HYGON", "infiniops_package_native", True),
            ):
                with self.subTest(name=name):
                    args = self.configure_command(
                        consumer, root / name, f"-DHOST_RUNTIME={host}", f"-DSELECTED={selected}",
                        f"-DInfiniRT_DIR={rt.as_posix()}", f"-DRT_BACKEND={rt_backend}",
                    )
                    (self.conflicting_runtimes if conflict else self.command)(args)

            for name, second, together, local_cpu, conflict in (
                ("linked-assemblies-compatible", "attention", True, False, False),
                ("linked-assemblies-cpu", "cpu", True, False, False),
                ("cpu-consumer-links-vendor-assembly", "attention", True, True, False),
                ("linked-assemblies-conflict", "dtk", True, False, True),
                ("independent-executables", "dtk", False, False, False),
            ):
                with self.subTest(name=name):
                    args = self.configure_command(
                        consumer, root / name, "-DSELECTED=infiniops_package_native",
                        f"-DINDEPENDENT_PACKAGE=infiniops_package_{second}",
                        f"-DLINK_TOGETHER={'ON' if together else 'OFF'}",
                        f"-DCPU_LOCAL_ASSEMBLY={'ON' if local_cpu else 'OFF'}",
                        f"-DInfiniRT_DIR={rt.as_posix()}",
                    )
                    if conflict:
                        result = subprocess.run(args, capture_output=True, timeout=90)
                        self.assertNotEqual(result.returncode, 0)
                        self.assertIn(b"INTERFACE_INFINIOPS_CUDA_RUNTIME", result.stderr)
                    else:
                        self.command(args)

            # Declared runtime dependencies must also be checked on CMake link
            # edges between packages, even when only one package is assembled.
            for dependency, conflict in (("attention", False), ("cpu", False), ("dtk", True)):
                with self.subTest(package_dependency=dependency):
                    args = self.configure_command(
                        consumer, root / f"package-dependency-{dependency}",
                        "-DSELECTED=infiniops_package_native",
                        f"-DPACKAGE_DEPENDENCY=infiniops_package_{dependency}",
                        f"-DInfiniRT_DIR={rt.as_posix()}",
                    )
                    (self.conflicting_runtimes if conflict else self.command)(args)

            # A second call would reuse the same generated registry output and
            # leave the first call's OBJECT targets linked to the consumer.
            repeated = self.configure_command(
                consumer, root / "installed-repeated", "-DHOST_RUNTIME=",
                "-DSELECTED=infiniops_package_native", "-DSECOND_ASSEMBLY=ON",
                f"-DInfiniRT_DIR={rt.as_posix()}",
            )
            result = subprocess.run(repeated, capture_output=True, text=True, timeout=90)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(
                "Provider packages already assembled for target consumer",
                result.stdout + result.stderr,
            )

    def test_runtime_hidden_behind_private_object_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "probe.cc").write_text("int probe() { return 0; }\n")
            (root / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.18)\nproject(PrivateRuntime LANGUAGES CXX)\n"
                f'include("{(ROOT / "cmake/ProviderPackages.cmake").as_posix()}")\n'
                "if(IMPORTED_VENDOR)\n"
                "  add_library(vendor INTERFACE IMPORTED)\n"
                "  set_target_properties(vendor PROPERTIES\n"
                "    INTERFACE_INFINIOPS_CUDA_RUNTIME ${VENDOR_RUNTIME}\n"
                "    COMPATIBLE_INTERFACE_STRING INFINIOPS_CUDA_RUNTIME)\n"
                "else()\n"
                "  add_library(vendor OBJECT probe.cc)\n"
                "  _infiniops_set_cuda_runtime(vendor ${VENDOR_RUNTIME})\n"
                "endif()\n"
                "add_library(helper OBJECT probe.cc)\n"
                "if(DEPENDENCY_WRAPPER STREQUAL \"link-only\")\n"
                '  target_link_libraries(helper INTERFACE "$<LINK_ONLY:vendor>")\n'
                "elseif(DEPENDENCY_WRAPPER STREQUAL \"build-interface\")\n"
                '  target_link_libraries(helper PRIVATE "$<BUILD_INTERFACE:vendor>")\n'
                "elseif(DEPENDENCY_WRAPPER STREQUAL \"nested\")\n"
                '  target_link_libraries(helper INTERFACE "$<LINK_ONLY:$<BUILD_INTERFACE:vendor>>")\n'
                "elseif(DEPENDENCY_WRAPPER STREQUAL \"install-interface\")\n"
                '  target_link_libraries(helper INTERFACE "$<INSTALL_INTERFACE:vendor>")\n'
                "elseif(DEPENDENCY_WRAPPER STREQUAL \"build-list\")\n"
                "  add_library(common INTERFACE)\n"
                '  target_link_libraries(helper PRIVATE "$<BUILD_INTERFACE:common;vendor>")\n'
                "elseif(DEPENDENCY_WRAPPER STREQUAL \"conditional\")\n"
                '  target_link_libraries(helper PRIVATE "$<$<CONFIG:Release>:vendor>")\n'
                "else()\n"
                "  target_link_libraries(helper PRIVATE vendor)\n"
                "endif()\n"
                "add_library(extension OBJECT probe.cc)\n"
                "target_link_libraries(extension PRIVATE helper)\n"
                "if(DECLARED_RUNTIME)\n"
                '  _infiniops_set_cuda_runtime(extension "${DECLARED_RUNTIME}")\n'
                "endif()\n"
                '_infiniops_select_cuda_runtime(resolved "${HOST_RUNTIME}" extension)\n'
                'if(NOT resolved STREQUAL EXPECTED_RUNTIME)\n'
                '  message(FATAL_ERROR "Wrong runtime for the assembled package: ${resolved}")\n'
                "endif()\n"
            )
            for kind in ("local", "imported"):
                for host, vendor, conflict in (("maca", "dtk", True), ("maca", "maca", False), ("", "dtk", False)):
                    with self.subTest(kind=kind, host=host, vendor=vendor):
                        args = self.configure_command(
                            root, root / f"{kind}-{host or 'cpu'}-{vendor}",
                            f"-DHOST_RUNTIME={host}", f"-DVENDOR_RUNTIME={vendor}",
                            f"-DEXPECTED_RUNTIME={vendor}",
                            f"-DIMPORTED_VENDOR={'ON' if kind == 'imported' else 'OFF'}",
                        )
                        (self.conflicting_runtimes if conflict else self.command)(args)
            for wrapper in ("build-list", "conditional"):
                with self.subTest(wrapper=wrapper, explicit_runtime="dtk"):
                    opts = (
                        "-DIMPORTED_VENDOR=ON", "-DVENDOR_RUNTIME=dtk", "-DEXPECTED_RUNTIME=dtk",
                        "-DDECLARED_RUNTIME=dtk", "-DCMAKE_BUILD_TYPE=Release",
                        f"-DDEPENDENCY_WRAPPER={wrapper}",
                    )
                    self.conflicting_runtimes(self.configure_command(
                        root, root / f"{wrapper}-conflict", "-DHOST_RUNTIME=maca", *opts
                    ))
                    self.command(self.configure_command(
                        root, root / f"{wrapper}-matching", "-DHOST_RUNTIME=dtk", *opts
                    ))
            for wrapper in ("link-only", "build-interface", "nested", "install-interface"):
                cases = (
                    (("maca", "maca", False),) if wrapper == "install-interface"
                    else (("maca", "dtk", True), ("", "dtk", False))
                )
                for host, expected, conflict in cases:
                    with self.subTest(wrapper=wrapper, host=host):
                        args = self.configure_command(
                            root, root / f"{wrapper}-{host or 'cpu'}", "-DIMPORTED_VENDOR=ON",
                            "-DVENDOR_RUNTIME=dtk", f"-DHOST_RUNTIME={host}",
                            f"-DEXPECTED_RUNTIME={expected}", f"-DDEPENDENCY_WRAPPER={wrapper}",
                        )
                        (self.conflicting_runtimes if conflict else self.command)(args)

    def test_nvidia_cuda_language_cannot_claim_vendor_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "provider.cc").write_text("int probe() { return 0; }\n")
            (root / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.18)\nproject(RuntimeTag LANGUAGES CXX)\n"
                "add_library(infiniops_build_settings INTERFACE)\n"
                f'include("{(ROOT / "cmake/ProviderPackages.cmake").as_posix()}")\n'
                'infiniops_add_provider_package(NAME probe ROOT "${CMAKE_CURRENT_SOURCE_DIR}" '
                'LANGUAGES CUDA CUDA_RUNTIME "${VENDOR_RUNTIME}" SOURCES provider.cc)\n'
            )
            for runtime in ("maca", "dtk"):
                with self.subTest(runtime=runtime):
                    args = self.configure_command(
                        root, root / runtime, f"-DVENDOR_RUNTIME={runtime}"
                    )
                    failed = subprocess.run(args, capture_output=True, text=True, timeout=90)
                    self.assertNotEqual(failed.returncode, 0)
                    self.assertIn(
                        "LANGUAGES CUDA uses the NVIDIA CUDAToolkit",
                        failed.stdout + failed.stderr,
                    )

    def test_ascend_aclnn_packages_share_the_same_runtime_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for sdk in ("first", "second"):
                libs = root / sdk / "lib64"
                libs.mkdir(parents=True)
                for library in ("ascendcl", "nnopbase", "opapi"):
                    (libs / f"lib{library}.so").touch()
            helper = ROOT / "providers/ascend/aclnn/common/PinnedInputs.cmake"
            (root / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.18)\nproject(AscendACLNN NONE)\n"
                f'include("{helper.as_posix()}")\n'
                'infiniops_ascend_aclnn_libraries(first "${CMAKE_CURRENT_SOURCE_DIR}/first")\n'
                'infiniops_ascend_aclnn_libraries(next "${CMAKE_CURRENT_SOURCE_DIR}/${NEXT}")\n',
                encoding="utf-8",
            )
            self.command(self.configure_command(root, root / "same", "-DNEXT=first"))
            conflict = subprocess.run(
                self.configure_command(root, root / "different", "-DNEXT=second"),
                capture_output=True, text=True, timeout=90,
            )
            self.assertNotEqual(conflict.returncode, 0, conflict.stdout + conflict.stderr)
            self.assertIn("Ascend ACLNN packages must select the same CANN libraries",
                          conflict.stdout + conflict.stderr)

    def test_vendor_sdk_checks_require_the_matching_rt_dependency_target(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for backend, helper, verify, dependency in (
                ("METAX", "platform_common/maca/verify_sdk.cmake",
                 'infiniops_verify_maca_sdk("${CMAKE_CURRENT_SOURCE_DIR}")',
                 "InfiniRT::BackendRuntime"),
                ("HYGON", "platform_hygon_pilot/dtk-cuda.cmake", "", "CUDA::cudart"),
            ):
                with self.subTest(backend=backend):
                    source = root / backend
                    source.mkdir()
                    (source / "CMakeLists.txt").write_text(
                        "cmake_minimum_required(VERSION 3.18)\nproject(RuntimeOrigin NONE)\n"
                        f'include("{(ROOT / "examples" / helper).as_posix()}")\n{verify}\n',
                        encoding="utf-8",
                    )
                    self.command(self.configure_command(
                        source, source / "disabled", f"-DInfiniRT_WITH_{backend}=OFF",
                    ))
                    result = subprocess.run(
                        self.configure_command(
                            source, source / "enabled", f"-DInfiniRT_WITH_{backend}=ON",
                        ), capture_output=True, text=True, timeout=90,
                    )
                    self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertIn(dependency, result.stderr)

    def test_hygon_rt_and_provider_resolve_the_same_dtk_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dtk = root / "DTK toolkit"
            other = root / "other toolkit"
            vendor_cudart = dtk / "lib64/libcudart.so"
            other_cudart = other / "lib64/libcudart.so"
            for toolkit in (dtk, other):
                for name in ("lib64/libcudart.so", "include/cuda_runtime.h",
                             "include/cuda_runtime_api.h"):
                    path = toolkit / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
            (root / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.18)\nproject(HygonRuntimeOrigin NONE)\n"
                "set(InfiniRT_WITH_HYGON ON)\n"
                "add_library(CUDA::cudart UNKNOWN IMPORTED)\n"
                "set_target_properties(CUDA::cudart PROPERTIES\n"
                '  IMPORTED_LOCATION "${RT_CUDART}"\n'
                '  INTERFACE_INCLUDE_DIRECTORIES "${RT_INCLUDES}")\n'
                "if(TEST_LINKED_PACKAGE)\n"
                "  set(INFINIOPS_ENABLE_LM_COMPAT ON)\n"
                "  set(INFINIOPS_LIBSTDCXX_ABI 0)\n"
                "  set(CMAKE_SYSTEM_NAME Linux)\n"
                "  add_library(infiniops_build_settings INTERFACE)\n"
                "  set(PILOT_OLD_SOURCE fixture)\n"
                "  set(PILOT_STACK_LOCK fixture)\n"
                "  set(HYGON_LINKED_ATTENTION_ROUTES varlen)\n"
                f'  include("{(ROOT / "examples/platform_hygon_linked_attention/provider-package.cmake").as_posix()}")\n'
                "else()\n"
                f'  include("{(ROOT / "examples/platform_hygon_pilot/dtk-cuda.cmake").as_posix()}")\n'
                "endif()\n",
                encoding="utf-8",
            )
            toolkit_option = f"-DHYGON_DTK_CUDA_ROOT={dtk.as_posix()}"
            vendor_include = (dtk / "include").as_posix()
            other_include = (other / "include").as_posix()
            for name, library, includes, expected_error, linked in (
                ("same", vendor_cudart, vendor_include, "", False),
                ("alias", vendor_cudart, f"{vendor_include}/../include", "", False),
                ("mixed-runtime", other_cudart, vendor_include, "libcudart.so", False),
                ("mixed-header", vendor_cudart, f"{other_include};{vendor_include}",
                 "resolved", False),
                ("missing-header", vendor_cudart, root.as_posix(),
                 "Cannot verify DTK cuda_runtime.h", False),
                ("linked-mixed-header", vendor_cudart, other_include, "resolved", True),
                ("linked-same-sdk", vendor_cudart, vendor_include,
                 "requires an absolute vendor extension path", True),
            ):
                with self.subTest(name=name):
                    args = self.configure_command(
                        root, root / name, toolkit_option, f"-DRT_CUDART={library.as_posix()}",
                        f"-DRT_INCLUDES={includes}", f"-DTEST_LINKED_PACKAGE={int(linked)}",
                    )
                    if not expected_error:
                        self.command(args)
                        continue
                    result = subprocess.run(args, capture_output=True, text=True, timeout=90)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(expected_error, result.stdout + result.stderr)
                    if expected_error == "resolved":
                        self.assertIn("cuda_runtime.h", result.stderr)

    def test_hygon_linked_aten_rechecks_frozen_hip_and_torch_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dtk = root / "fixed DTK" / "cuda/cuda-12"
            dtk.mkdir(parents=True)
            for name in ("include/cuda_runtime.h", "include/cuda_runtime_api.h", "lib64/libcudart.so"):
                path = dtk / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            hip = root / "fixed DTK" / "hip/include"
            other_hip = root / "other DTK" / "hip/include"
            torch = root / "old torch"
            inputs = {"hip/hip_runtime_api.h": hip / "hip/hip_runtime_api.h"}
            inputs["include/c10/hip/HIPStream.h"] = torch / "include/c10/hip/HIPStream.h"
            for name in ("torch", "torch_cpu", "c10", "torch_hip", "c10_hip"):
                relative = f"lib/lib{name}.so"
                inputs[relative] = torch / relative
            for name, path in inputs.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(name.encode())
            shutil.copytree(hip, other_hip)
            lock = root / "dependency lock.sha256"
            lock.write_text("".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}\n"
                                    for name, path in inputs.items()), encoding="utf-8")
            fixed = root / "fixed-source"
            source_files = {}
            devices = ("Hygon", "Nvidia", "Cpu", "Metax", "Ascend", "Cambricon", "A", "B", "C")
            for name, body in {
                "torch/hygon/c10.h": "// fixed host helper\n",
                "torch/tensor_.h": "// fixed tensor helper\n",
                "torch/ops/add/add.h": "// fixed Add declaration\n",
                "torch/ops/gemm/gemm.h": "// fixed Gemm declaration\n",
                "torch/ops/add/add.cc": "".join(
                    f"template class Operator<Add, Device::Type::k{device}, 1>;\n"
                    for device in devices
                ),
                "torch/ops/gemm/gemm.cc": "".join(
                    f"template class Operator<Gemm, Device::Type::k{device}, 2>;\n"
                    for device in devices
                ),
            }.items():
                path = fixed / "src" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(body.encode())
                source_files[f"src/{name}"] = hashlib.sha256(path.read_bytes()).hexdigest()
            stack = root / "stack.json"
            stack.write_text(json.dumps({"projects": {"InfiniOps": {
                "revision": "fixture", "files": source_files,
            }}}), encoding="utf-8")
            (root / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.18)\nproject(HygonLinkedInputs CXX)\n"
                "set(CMAKE_SYSTEM_NAME Linux)\nset(INFINIOPS_ENABLE_LM_COMPAT ON)\n"
                "set(INFINIOPS_LIBSTDCXX_ABI 0)\nset(HYGON_ATEN_ROUTES add)\n"
                "set(InfiniRT_WITH_HYGON ON)\n"
                "add_library(CUDA::cudart UNKNOWN IMPORTED)\n"
                'set_target_properties(CUDA::cudart PROPERTIES\n'
                '  IMPORTED_LOCATION "${HYGON_DTK_CUDA_ROOT}/lib64/libcudart.so"\n'
                '  INTERFACE_INCLUDE_DIRECTORIES "${HYGON_DTK_CUDA_ROOT}/include")\n'
                "add_library(infiniops_build_settings INTERFACE)\n"
                f'include("{(ROOT / "cmake/ProviderPackages.cmake").as_posix()}")\n'
                f'set(PILOT_OLD_SOURCE "{fixed.as_posix()}")\n'
                f'set(PILOT_STACK_LOCK "{stack.as_posix()}")\n'
                'if(TEST_LEGACY_DIRECT)\n'
                f'  include("{(ROOT / "legacy/providers/hygon/linked_torch/provider-package.cmake").as_posix()}")\n'
                'endif()\n'
                'if(NOT TEST_LEGACY_DIRECT OR TEST_LEGACY_ALIAS)\n'
                f'  include("{(ROOT / "examples/platform_hygon_linked_attention/provider-package.cmake").as_posix()}")\n'
                'endif()\n'
                'get_target_property(adapters infiniops_package_hygon_linked_attention INFINIOPS_PROVIDER_SOURCES)\n'
                'if(NOT adapters MATCHES "/legacy/providers/hygon/linked_torch/providers/add[.]cc$")\n'
                '  message(FATAL_ERROR "Hygon linked compatibility source must live under legacy")\n'
                'endif()\n'
                'get_target_property(links infiniops_package_hygon_dtk_aten_add LINK_LIBRARIES)\n'
                'if(links MATCHES "flash_attn" OR NOT links MATCHES "libtorch_hip")\n'
                '  message(FATAL_ERROR "ATen Add must link the pinned Torch HIP SDK only")\n'
                'endif()\n'
                "add_custom_target(check_inputs)\n", encoding="utf-8",
            )
            options = (f"-DHYGON_DTK_CUDA_ROOT={dtk.as_posix()}",
                       f"-DHYGON_LINKED_TORCH_ROOT={torch.as_posix()}")
            locked = f"-DHYGON_LINKED_DEPENDENCY_LOCK={lock.as_posix()}"
            hip_option = f"-DHYGON_LINKED_HIP_INCLUDE_DIR={hip.as_posix()}"
            for name, argv, diagnostic in (
                ("mixed-hip", (locked, f"-DHYGON_LINKED_HIP_INCLUDE_DIR={other_hip.as_posix()}"),
                 "HIP include tree from the same DTK installation"),
                ("missing-lock", (hip_option,), "Set HYGON_LINKED_DEPENDENCY_LOCK"),
            ):
                with self.subTest(name=name):
                    cmd = self.configure_command(root, root / name, *options, *argv)
                    result = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(diagnostic, result.stdout + result.stderr)
            build = root / "verified"
            args = self.configure_command(root, build, *options, locked, hip_option + "/../include")
            self.command(args)
            for alias in ("OFF", "ON"):
                with self.subTest(direct=True, alias=alias):
                    command = self.configure_command(root, root / f"direct-{alias}", *options, locked,
                                                     hip_option, "-DTEST_LEGACY_DIRECT=ON",
                                                     f"-DTEST_LEGACY_ALIAS={alias}",
                                                     f"-DPython3_ROOT_DIR={Path(sys.executable).parent.as_posix()}")
                    self.command([part for part in command if not part.startswith("-DPython3_EXECUTABLE=")])
            rebuild = [args[0], "--build", str(build), "--target", "check_inputs"]
            self.command(rebuild)
            for name in ("lib/libtorch_hip.so", "hip/hip_runtime_api.h"):
                with self.subTest(changed=name):
                    original = inputs[name].read_bytes()
                    inputs[name].write_bytes(b"replacement from another installation")
                    result = subprocess.run(rebuild, capture_output=True, text=True, timeout=90)
                    inputs[name].write_bytes(original)
                    self.assertNotEqual(result.returncode, 0)
                    diagnostic = " ".join((result.stdout + result.stderr).split())
                    self.assertIn(f"differs from the frozen manifest: {name}", diagnostic)
                    self.command(rebuild)

    def test_metax_provider_and_rt_use_the_same_sdk_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "MACA toolkit"
            second = root / "other MACA toolkit"
            for sdk in (first, second):
                for name in ("lib/libmcruntime.so", "include/mcr/mc_runtime.h"):
                    path = sdk / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(sdk.name)
            verifier = ROOT / "examples/platform_common/maca/verify_sdk.cmake"
            (root / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.18)\nproject(MacaRuntimeOrigin NONE)\n"
                "set(InfiniRT_WITH_METAX ON)\n"
                "add_library(InfiniRT::BackendRuntime INTERFACE IMPORTED)\n"
                "set_target_properties(InfiniRT::BackendRuntime PROPERTIES\n"
                '  INTERFACE_LINK_LIBRARIES "${RT_LIBRARY}"\n'
                '  INTERFACE_INCLUDE_DIRECTORIES "${RT_INCLUDE}")\n'
                f'include("{verifier.as_posix()}")\n'
                'infiniops_verify_maca_sdk("${PROVIDER_ROOT}")\n',
                encoding="utf-8",
            )
            for name, provider, include, expected_error in (
                ("same", first, first, ""),
                ("alias", first / ".." / first.name, first, ""),
                ("foreign-runtime", second, first, "libmcruntime.so"),
                ("foreign-headers", first, second, "mc_runtime.h"),
            ):
                with self.subTest(name=name):
                    args = self.configure_command(
                        root, root / name, f"-DPROVIDER_ROOT={provider.as_posix()}",
                        f"-DRT_LIBRARY={(first / 'lib/libmcruntime.so').as_posix()}",
                        f"-DRT_INCLUDE={(include / 'include').as_posix()}",
                    )
                    if not expected_error:
                        self.command(args)
                        continue
                    result = subprocess.run(args, capture_output=True, text=True, timeout=90)
                    self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertIn("MetaX InfiniRT resolved", result.stderr)
                    self.assertIn(expected_error, result.stderr)

    def test_metax_linked_package_rechecks_sources_and_elf_on_incremental_build(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            package_path = Path("legacy/providers/metax/linked_attention")
            package = root / package_path
            (package / "providers").mkdir(parents=True)
            (package / "providers/attention.cc").write_text("int attention_fixture;\n")
            real_package = ROOT / package_path
            maca = Path("providers/metax/maca")
            shutil.copytree(ROOT / maca, root / maca)
            common = Path("providers/common/cuda_style")
            shutil.copytree(ROOT / common, root / common)
            shutil.copyfile(real_package / "prepare_source.py", package / "prepare_source.py")
            shutil.copyfile(real_package / "provider-package.cmake", package / "provider-package.cmake")
            spec = importlib.util.spec_from_file_location("linked_source", package / "prepare_source.py")
            linked_source = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(linked_source)

            source = root / "pinned source"
            files = {}
            source_data = b"// fixed header\n"
            names = list(linked_source.SHARED)
            for route in linked_source.ROUTES:
                names.append(f"linked/torch/ops/{route}.h")
                names.extend(f"linked/torch/metax/ops/{route}/flash_attn.{suffix}"
                             for suffix in ("h", "cc"))
            for name in names:
                path = source / "src" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(source_data)
                files[f"src/{name}"] = hashlib.sha256(source_data).hexdigest()
            # The linked package also uses the standalone Argmax support
            # headers. Lock the test's headers in its copied package only.
            argmax_manifest = root / maca / "linked_argmax/native-source.sha256"
            argmax_inputs = []
            for line in argmax_manifest.read_text().splitlines():
                relative = line.split(maxsplit=1)[1]
                path = source / "src" / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(source_data)
                argmax_inputs.append(f"{hashlib.sha256(source_data).hexdigest()} {relative}\n")
            argmax_manifest.write_text("".join(argmax_inputs), encoding="utf-8")
            lock = root / "stack lock.json"
            lock.write_text(json.dumps({"projects": {"InfiniOps": {
                "revision": linked_source.REVISION, "files": files,
            }}}))

            elf = root / "flash_attn_2_cuda.cpython-310-x86_64-linux-gnu.so"
            elf.write_bytes(b"extension fixture for digest validation")
            helper = root / maca / "linked_torch/AttentionProvider.cmake"
            config = helper.read_text()
            # Substitute only the frozen ELF digest. The fixture never links a vendor binary.
            lock_digest_marker = 'NOT _flash_sha STREQUAL "'
            start = config.index(lock_digest_marker) + len(lock_digest_marker)
            config = config[:start] + hashlib.sha256(elf.read_bytes()).hexdigest() + config[start + 64:]
            helper.write_text(config)
            runtime = root / "lib/libmcruntime.so"
            header = root / "include/mcr/mc_runtime.h"
            for path in (runtime, header):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            (root / "CMakeLists.txt").write_text(
                "cmake_minimum_required(VERSION 3.18)\nproject(LinkedDrift LANGUAGES CXX)\n"
                "add_library(infiniops_build_settings INTERFACE)\n"
                f'include("{(ROOT / "cmake/ProviderPackages.cmake").as_posix()}")\n'
                "set(CMAKE_SYSTEM_NAME Linux)\n"
                "set(INFINIOPS_ENABLE_LM_COMPAT ON)\nset(INFINIOPS_LIBSTDCXX_ABI 1)\n"
                "set(InfiniRT_WITH_METAX ON)\n"
                "add_library(InfiniRT::BackendRuntime INTERFACE IMPORTED)\n"
                f'set_property(TARGET InfiniRT::BackendRuntime PROPERTY INTERFACE_LINK_LIBRARIES "{runtime.as_posix()}")\n'
                f'set_property(TARGET InfiniRT::BackendRuntime PROPERTY INTERFACE_INCLUDE_DIRECTORIES "{header.parents[1].as_posix()}")\n'
                f'set(META_LINKED_FIXED_SOURCE "{source.as_posix()}")\n'
                f'set(META_LINKED_STACK_LOCK "{lock.as_posix()}")\n'
                'set(METAX_LINKED_TORCH_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")\n'
                'set(METAX_LINKED_BRIDGE_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")\n'
                'set(METAX_LINKED_SDK_ROOT "${CMAKE_CURRENT_SOURCE_DIR}")\n'
                f'set(METAX_LINKED_FLASH_ATTENTION_LIBRARY "{elf.as_posix()}")\n'
                f'include("{(package / "provider-package.cmake").as_posix()}")\n'
                "add_custom_target(check_inputs)\n"
            )
            build = root / "build"
            args = self.configure_command(root, build)
            self.command(args)
            build_again = [args[0], "--build", str(build), "--target", "check_inputs"]
            self.command(build_again)
            self.command([args[0], "-E", "sleep", "1"])
            source_header = source / "src" / linked_source.SHARED[0]
            source_header.write_bytes(b"// drift in source used by the linked package\n")
            result = subprocess.run(build_again, capture_output=True, text=True, timeout=90)
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("Fixed MetaX linked source differs", result.stdout + result.stderr)
            source_header.write_bytes(source_data)
            self.command(build_again)
            self.command([args[0], "-E", "sleep", "1"])
            elf.write_bytes(b"replacement extension")
            result = subprocess.run(build_again, capture_output=True, text=True, timeout=90)
            self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("MetaX linked Attention requires the qualified", result.stdout + result.stderr)

    def conflicting_runtimes(self, args):
        result = subprocess.run(args, capture_output=True, text=True, timeout=90)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Conflicting CUDA runtimes", result.stdout + result.stderr)

    @staticmethod
    def command(args):
        result = subprocess.run(args, capture_output=True, text=True, timeout=120)
        if result.returncode:
            raise AssertionError(f"{args}\n{result.stdout}\n{result.stderr}")


if __name__ == "__main__":
    unittest.main()
