#!/usr/bin/env python3
"""Compare legacy slot queries against two installed SDKs without opening a GPU."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conformance.runtime_libraries import read_runtime_lock, verify_runtime_paths
from conformance.sources import sha256_file


DEVICES = {"cpu": "kCpu", "nvidia": "kNvidia", "ascend": "kAscend",
           "cambricon": "kCambricon", "metax": "kMetax", "hygon": "kHygon", "invalid": "kCount"}
CMAKE = """cmake_minimum_required(VERSION 3.18)
project(legacy_dispatch_queries LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED PATHS "${sdk}/lib/cmake/InfiniOps" NO_DEFAULT_PATH)
if(NOT DEFINED query_source)
  set(query_source query.cc)
endif()
if(query_python_host)
  add_library(query SHARED "${query_source}")
else()
  add_executable(query "${query_source}")
endif()
function(configure_query target)
  if(query_python_host)
    target_compile_definitions(${target} PRIVATE QUERY_PYTHON_HOST=1)
  endif()
  target_compile_features(${target} PRIVATE cxx_std_17)
  target_compile_definitions(${target} PRIVATE _GLIBCXX_USE_CXX11_ABI=${query_cxx11_abi})
  target_link_libraries(${target} PRIVATE InfiniOps::infiniops)
endfunction()
configure_query(query)
if(query_inspect_elf)
  add_library(query_object OBJECT "${query_source}")
  set_property(TARGET query_object PROPERTY EXCLUDE_FROM_ALL TRUE)
  configure_query(query_object)
  file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/query-object-path.txt"
    CONTENT "$<TARGET_OBJECTS:query_object>\\n")
endif()
file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/ops-path.txt" CONTENT "$<TARGET_FILE:InfiniOps::infiniops>\\n")
file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/query-path.txt" CONTENT "$<TARGET_FILE:query>\\n")
"""
PYTHON_QUERY = """import ctypes
import importlib
import sys

for module in sys.argv[2:]:
    importlib.import_module(module)
query = ctypes.CDLL(sys.argv[1]).infiniops_dispatch_queries
query.argtypes = []
query.restype = ctypes.c_int
raise SystemExit(query())
"""
CPP = """#include <infini/ops.h>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <typeinfo>
@HEADERS@

namespace {
using Type = infini::ops::Device::Type;

template <class Op>
void query(const char *name, const char *device, Type type) {
  std::cout << device << '\t' << name << '\t';
  for (auto slot : Op::active_implementation_indices(type)) {
    std::cout << slot << ',';
  }
  std::cout << '\t';
  try {
    const auto config = Op::DefaultConfig(type);
    std::cout << "available\\t" << config.implementation_index();
  } catch (const std::exception &error) {
    std::cout << "rejected\\t" << typeid(error).name() << '\t' << error.what();
  }
  std::cout << '\\n';
}
}

#ifdef QUERY_PYTHON_HOST
extern "C" int infiniops_dispatch_queries() {
#else
int main() {
#endif
@QUERIES@
  std::ifstream maps("/proc/self/maps");
  if (!maps.is_open()) {
    return 2;
  }
  std::string line;
  while (std::getline(maps, line)) {
    const auto path = line.find('/');
    if (path != std::string::npos) {
      const auto name = line.substr(line.find_last_of('/') + 1);
      if (name == "libinfiniops.so" || name == "libinfinirt.so") {
        std::cout << "mapped\\t" << line.substr(path) << '\\n';
      }
@RUNTIME_MAPS@
    }
  }
  return 0;
}
"""


def source(entries, devices, runtime_families=()):
    names = [(item["operator"], item["class_name"]) for item in entries]
    if len(names) != len({name for name, _ in names}) or any(
        not re.fullmatch(r"[a-z][a-z0-9_]*", name) or not re.fullmatch(r"[A-Z]\w*", cpp)
        for name, cpp in names
    ):
        raise ValueError("Unexpected LM class or generated include")
    headers = "\n".join(f"#include <base/{name}.h>" for name, _ in names)
    body = "\n".join(f'  query<infini::ops::{cpp}>("{name}", "{device}", Type::{DEVICES[device]});'
                     for device in devices for name, cpp in names)
    runtime_maps = ""
    if runtime_families:
        stems = ", ".join(json.dumps(name) for name in runtime_families)
        runtime_maps = f"""      for (const std::string stem : {{{stems}}}) {{
        if (name == stem || name.rfind(stem + ".", 0) == 0 || name == stem + " (deleted)") {{
          std::cout << "runtime-map\\t" << line.substr(path) << '\\n';
          break;
        }}
      }}"""
    return (CPP.replace("@HEADERS@", headers).replace("@QUERIES@", body)
            .replace("@RUNTIME_MAPS@\n", runtime_maps + "\n" if runtime_maps else ""))


def track(command, directory, label, env):
    result = subprocess.run(command, cwd=directory, env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=300)
    log = directory / f"{label}.log"
    log.write_text(result.stdout, encoding="utf-8")
    error_log = directory / f"{label}.stderr.log"
    if result.stderr:
        error_log.write_text(result.stderr, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(f"{label} failed; see {log}" +
                           (f" and {error_log}" if result.stderr else ""))
    return result.stdout


def parse(raw, entries, devices, sdk, rt_prefix=None):
    mapped, rows = set(), {}
    for line in raw.splitlines():
        if line.startswith("runtime-map\t"):
            continue
        if line.startswith("mapped\t"):
            mapped.add(Path(line.split("\t", 1)[1]).resolve())
            continue
        device, name, slots, status, result, *message = line.split("\t")
        key = f"{device}/{name}"
        if key in rows or status not in ("available", "rejected"):
            raise ValueError(f"Invalid or duplicate slot observation: {line}")
        rows[key] = {"active": [int(slot) for slot in slots.split(",") if slot],
                     "default": int(result) if status == "available" else
                     {"exception": result, "message": "\t".join(message)}}
    expected = {f"{d}/{entry['operator']}" for d in devices for entry in entries}
    if rows.keys() != expected:
        raise ValueError("Installed SDK observations are incomplete")
    allowed = {(sdk / "lib/libinfiniops.so").resolve(),
               ((rt_prefix or sdk) / "lib/libinfinirt.so").resolve()}
    if mapped != allowed:
        raise ValueError(f"Consumer mapped different SDK libraries: {mapped}")
    return rows, {str(path): sha256_file(path) for path in sorted(mapped)}


def verify_runtime_mappings(raw, lock):
    paths = {line.split("\t", 1)[1] for line in raw.splitlines() if line.startswith("runtime-map\t")}
    return verify_runtime_paths(paths, lock)


def baseline_query_exports(references, exported, entries):
    """Match the verification object's exact legacy query references to ELF exports."""
    methods = ("active_implementation_indices", "DefaultConfig")
    query = re.compile(
        r"infini::ops::Operator<infini::ops::(\w+), .+, 0u(?:l|ll)?>::"
        r"(active_implementation_indices|DefaultConfig)\(infini::rt::Device::Type\)"
    )
    required = {}
    for line in references.splitlines():
        fields = line.strip().split(None, 1)
        if len(fields) != 2 or fields[0] != "U":
            continue
        match = query.fullmatch(fields[1])
        if match:
            key = match.groups()
            if key in required:
                raise ValueError(f"Ambiguous legacy query reference: {key}")
            required[key] = fields[1]
    definitions = set()
    for line in exported.splitlines():
        fields = line.split(None, 2)
        if len(fields) == 3 and fields[1] in ("T", "W"):
            definitions.add(fields[2].split("@@", 1)[0])
    available, absent = [], {}
    for entry in entries:
        cpp = entry["class_name"]
        keys = [(cpp, method) for method in methods]
        if not all(key in required for key in keys):
            raise ValueError(f"Missing verifier query reference for {cpp}")
        names = [required[key] for key in keys]
        found = [symbol in definitions for symbol in names]
        if all(found):
            available.append(entry)
        elif any(found):
            raise ValueError(f"Only one required query is exported for {cpp}")
        else:
            absent[entry["operator"]] = names
    if not available:
        raise ValueError("Baseline SDK exports none of the requested query pairs")
    return available, absent


def compare(old, new, inventory, output, devices, toolkit=None, *, rt_prefix=None,
            dependency_prefixes=(), cmake="cmake", generator="Ninja", compiler=None,
            cxx11_abi=0, python_host=None, python_init_modules=(), runtime_dirs_extra=(),
            allow_unexported_baseline_queries=False, runtime_lock=None):
    entries = json.loads(inventory.read_text(encoding="utf-8"))["profile"]["entries"]
    if not entries or len(devices) != len(set(devices)):
        raise ValueError("Operator families and unique device types are required")
    if cxx11_abi not in (0, 1):
        raise ValueError("The libstdc++ ABI must be 0 or 1")
    if python_init_modules and not python_host:
        raise ValueError("Python initialization modules require a Python host")
    runtime_data = runtime_lock.read_bytes() if runtime_lock is not None else None
    expected_runtime = read_runtime_lock(runtime_data) if runtime_data is not None else {}
    output.mkdir()
    if expected_runtime:
        (output / "runtime.lock.json").write_bytes(runtime_data)
    (output / "CMakeLists.txt").write_text(CMAKE, encoding="utf-8")
    (output / "query.cc").write_text(source(entries, devices, expected_runtime), encoding="utf-8")
    reports = {}
    absent = {}
    for label, sdk in (("baseline", old), ("candidate", new)):
        build = output / label
        build.mkdir()
        prefixes = list(dict.fromkeys([sdk, rt_prefix or sdk, *dependency_prefixes]))
        runtime_dirs = [prefix / "lib" for prefix in prefixes]
        runtime_dirs.extend(prefix / "lib64" for prefix in dependency_prefixes)
        runtime_dirs.extend(runtime_dirs_extra)
        env = {"PATH": os.environ["PATH"], "LANG": "C.UTF-8", "HOME": str(build),
               "CUDA_VISIBLE_DEVICES": ""}
        configure = [cmake, "-S", str(output), "-B", str(build), "-G", generator,
                     f"-Dsdk={sdk}", f"-Dquery_cxx11_abi={cxx11_abi}",
                     "-DCMAKE_PREFIX_PATH=" + ";".join(map(str, prefixes))]
        if python_host:
            configure.append("-Dquery_python_host=ON")
        if toolkit:
            configure.append(f"-DCUDAToolkit_ROOT={toolkit}")
            runtime_dirs.append(toolkit / "lib64")
        if compiler:
            configure.append(f"-DCMAKE_CXX_COMPILER={compiler}")
        inspect = allow_unexported_baseline_queries and label == "baseline"
        if inspect:
            configure.append("-Dquery_inspect_elf=ON")
        env["LD_LIBRARY_PATH"] = os.pathsep.join(map(str, runtime_dirs))
        track(configure, build, "configure", env)
        library = Path((build / "ops-path.txt").read_text().strip()).resolve()
        if library != (sdk / "lib/libinfiniops.so").resolve():
            raise RuntimeError("Public CMake target selected a different SDK")
        observed_entries = entries
        if inspect:
            inspected_digest = sha256_file(library)
            track([cmake, "--build", str(build), "--target", "query_object", "--parallel", "2"],
                  build, "compile-query-object", env)
            obj = (build / "query-object-path.txt").read_text(encoding="utf-8").strip()
            references = track(["nm", "-u", "--demangle", obj], build, "required-query-symbols", env)
            exports = track(["nm", "-D", "--defined-only", "--extern-only", "--demangle", str(library)],
                            build, "exported-symbols", env)
            observed_entries, absent = baseline_query_exports(references, exports, entries)
            if absent:
                reduced = output / "baseline-query.cc"
                reduced.write_text(source(observed_entries, devices, expected_runtime), encoding="utf-8")
                track([*configure, f"-Dquery_source={reduced}"], build, "configure-exported-queries", env)
        track([cmake, "--build", str(build), "--parallel", "2"], build, "build", env)
        query = (build / "query-path.txt").read_text(encoding="utf-8").strip()
        command = ([str(python_host), "-I", "-c", PYTHON_QUERY, query, *python_init_modules]
                   if python_host else [query])
        raw = track(command, build, "queries", env)
        rows, libraries = parse(raw, observed_entries, devices, sdk, rt_prefix)
        if inspect and libraries[str(library)] != inspected_digest:
            raise RuntimeError("Loaded baseline Ops differs from the inspected ELF")
        reports[label] = {"observed": rows, "sdk_libraries": libraries,
                          "binary_sha256": sha256_file(Path(query)),
                          "output_sha256": sha256_file(build / "queries.log")}
        if expected_runtime:
            reports[label]["vendor_libraries"] = verify_runtime_mappings(raw, expected_runtime)
    old_rows, new_rows = (reports[role]["observed"] for role in ("baseline", "candidate"))
    differences = {key: {"baseline": value, "candidate": new_rows[key]}
                   for key, value in old_rows.items() if value != new_rows[key]}
    for device in devices:
        for name in absent:
            key = f"{device}/{name}"
            candidate = new_rows[key]
            if candidate["active"] or isinstance(candidate["default"], int):
                differences[key] = {"baseline": "query_not_exported", "candidate": candidate}
    scope = "LEGACY_DISPATCH_EXPORTED_QUERIES" if absent else "LEGACY_DISPATCH_QUERIES"
    status = scope + ("_DIFFER" if differences else "_MATCH")
    result = {"status": status,
              "devices": devices, "observations": len(old_rows), "families": len(entries),
              "cxx11_abi": cxx11_abi,
              "host": "python" if python_host else "native",
              "python_init_modules": list(python_init_modules),
              "query_source_sha256": sha256_file(output / "query.cc"), "differences": differences,
              "gpu_executed": False, "artifacts": reports}
    if absent:
        result["baseline_unexported_queries"] = absent
        result["baseline_query_source_sha256"] = sha256_file(output / "baseline-query.cc")
    if expected_runtime:
        result["runtime_lock_sha256"] = sha256_file(output / "runtime.lock.json")
    (output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    return int(bool(differences))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    def path(value):
        return Path(value).resolve()

    for name in ("baseline", "candidate", "inventory", "output"):
        parser.add_argument("--" + name, type=path, required=True)
    parser.add_argument("--toolkit", type=path, help="CUDA or vendor CUDA-compatible toolkit")
    parser.add_argument("--rt-prefix", type=path, help="single InfiniRT SDK shared by both releases")
    parser.add_argument("--dependency-prefix", type=path, action="append", default=[],
                        help="installed vendor dependency root, with lib or lib64")
    parser.add_argument("--runtime-library-dir", type=path, action="append", default=[],
                        help="additional directory containing fixed runtime libraries")
    parser.add_argument("--runtime-lock", type=path,
                        help="JSON lock of vendor DSO families to attest after installed SDK queries")
    parser.add_argument("--python-host", type=lambda value: Path(value).absolute(),
                        help="run the metadata consumer inside this CPython interpreter")
    parser.add_argument("--python-init-module", action="append", default=[],
                        help="initialize a vendor package before loading the metadata consumer")
    parser.add_argument("--cmake", default="cmake")
    parser.add_argument("--generator", default="Ninja")
    parser.add_argument("--compiler", type=path)
    parser.add_argument("--cxx11-abi", type=int, choices=(0, 1), default=0)
    parser.add_argument("--devices", nargs="+", choices=tuple(DEVICES), required=True)
    parser.add_argument("--allow-unexported-baseline-queries", action="store_true",
                        help="report absent pairs from the baseline ELF and query all candidate families")
    args = parser.parse_args()
    return compare(args.baseline, args.candidate, args.inventory, args.output, args.devices, args.toolkit,
                   rt_prefix=args.rt_prefix, dependency_prefixes=args.dependency_prefix,
                   cmake=args.cmake, generator=args.generator, compiler=args.compiler,
                   cxx11_abi=args.cxx11_abi, python_host=args.python_host,
                   python_init_modules=args.python_init_module,
                   runtime_dirs_extra=args.runtime_library_dir,
                   allow_unexported_baseline_queries=args.allow_unexported_baseline_queries,
                   runtime_lock=args.runtime_lock)


if __name__ == "__main__":
    raise SystemExit(main())
