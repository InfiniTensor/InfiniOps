"""Build two isolated Add DSOs from frozen r7, verify, then optionally screen.

All outputs are fresh. Frozen product libraries, source and old evidence are
read-only inputs. No performance result from this experiment qualifies release.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import generate

R7_DSO = "ed94c43e52a60e4e16698afe4ec5e3a00ee7f553b142dcabdb5f51c0aa622eab"
BENCH = "6e78b3d7cac4a1c082d5f8ed70e820cc7a8151925a4663e70606edfb0b6a4371"
RUNNER = "c3bef764fc706b4415e455672dd47001b03ee0570113ec02ab0d380b6a3d3208"
GENERATOR = "3033640e73c6cc4c0d504afb394bbc351d04f490953ae244ad69a5160bfd1826"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, sort_keys=True)
        file.write("\n")


def command(args, cwd, label, env):
    start = time.time()
    args = [str(arg) for arg in args]
    result = subprocess.run(args, cwd=cwd, env=env, capture_output=True, text=True)
    (cwd / f"{label}.stdout.log").write_text(result.stdout, encoding="utf-8")
    (cwd / f"{label}.stderr.log").write_text(result.stderr, encoding="utf-8")
    write(cwd / f"{label}.command.json", {
        "argv": args, "cwd": str(cwd), "exit_code": result.returncode,
        "started_unix": start, "elapsed_seconds": time.time() - start,
    })
    print(f"{label}: {result.returncode}", flush=True)
    if result.returncode:
        raise RuntimeError(f"{label} failed: {result.stderr[-1200:]}")
    return result.stdout


def run(options):
    source, sdk, work, cuda = (getattr(options, name).resolve()
                               for name in ("source", "sdk", "work", "cuda"))
    here = Path(__file__).resolve().parent
    work.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ)
    for key in ("LD_PRELOAD", "LD_AUDIT", "LD_LIBRARY_PATH"):
        env.pop(key, None)
    env.update(OMP_NUM_THREADS="1", OMP_DYNAMIC="FALSE", CUDA_VISIBLE_DEVICES="0")
    report = {"qualification": "NOT_EVALUATED", "status": "STARTED",
              "purpose": "isolated Add execution-parameter ABI experiment",
              "source": str(source), "product_sdk": str(sdk), "artifacts": {}}
    try:
        required = {
            sdk / "lib/libinfiniops.so": R7_DSO,
            source / "tests/bench_lm_call.cc": BENCH,
            source / "verification/tools/screen_lm_call_performance.py": RUNNER,
            source / "legacy/tools/generate_compat.py": GENERATOR,
        }
        for path, expected in required.items():
            if sha(path) != expected:
                raise ValueError(f"frozen input hash mismatch: {path}")
        report["frozen_inputs"] = {str(path): expected for path, expected in required.items()}
        # Every hand-written core header must be identical to the installed r7.
        headers = {}
        for path in sorted((source / "include").rglob("*")):
            if path.is_file():
                relative = path.relative_to(source / "include")
                if sha(path) != sha(sdk / "include" / relative):
                    raise ValueError(f"installed core header differs: {relative}")
                headers[str(relative)] = sha(path)
        report["unchanged_core_headers"] = headers
        report["unchanged_core_sources"] = {
            name: sha(source / "src" / name) for name in ("runtime.cc", "registry.cc")
        }
        command([sys.executable, source / "tools/verify_native_inputs.py",
                 "--native", source / "providers/lm_native",
                 "--declarations", source / "legacy/frozen/infiniops-1ca4777",
                 "--lock", source / "profiles/infini_lm/inputs/stack.lock.json"],
                work, "verify-native-inputs", env)
        command([sys.executable, source / "legacy/tools/generate_compat.py",
                 "--source", source / "legacy/frozen/infiniops-1ca4777",
                 "--inventory", source / "profiles/infini_lm/inputs/lm-inventory.json",
                 "--provider-root", source / "providers/lm_native/src",
                 "--output", work / "generated/include"], work, "generate-compat", env)
        for path in (work / "generated/include").rglob("*.h"):
            relative = path.relative_to(work / "generated/include")
            if sha(path) != sha(sdk / "include" / relative):
                raise ValueError(f"generated r7 header differs: {relative}")
        report["compat_add_bridge_sha256"] = sha(work / "generated/src/compat_add.cc")
        report["transformations"] = generate.generate(source, work / "adapters")
        report["experiment_files"] = {
            path.name: sha(path) for path in sorted(here.iterdir()) if path.is_file()
        }
        command([options.compiler, "--version"], work, "compiler-version", env)
        command([cuda / "bin/nvcc", "--version"], work, "nvcc-version", env)
        include = ["-I" + str(sdk / "include"),
                   "-I" + str(work / "adapters"),
                   "-I" + str(source / "providers/lm_native/src"),
                   "-I" + str(cuda / "include")]
        defines = ["-DINFINIOPS_BUILDING_LIBRARY=1", "-DWITH_CPU=1", "-DWITH_NVIDIA=1",
                   "-Dinfiniops_EXPORTS", "-D_GLIBCXX_USE_CXX11_ABI=0"]
        cpp_flags = ["-std=c++17", "-O3", "-DNDEBUG", "-fPIC", "-fopenmp"]
        cuda_flags = ["-std=c++17", "-O3", "-DNDEBUG",
                      "--generate-code=arch=compute_80,code=[compute_80,sm_80]",
                      "-Xcompiler=-fPIC", "-Xcompiler=-fopenmp"]
        # Core and generated Add bridge are each compiled once and the exact
        # same object bytes are linked into both DSOs. Only provider Input differs.
        common_objects = []
        for name in ("runtime", "registry"):
            target = work / f"{name}.o"
            command([options.compiler, *cpp_flags, *defines, *include, "-c",
                     source / f"src/{name}.cc", "-o", target], work, f"compile-{name}", env)
            common_objects.append(target)
        bridge = work / "compat_add.o"
        command([cuda / "bin/nvcc", *cuda_flags, *defines, *include, "-x", "cu", "-c",
                 work / "generated/src/compat_add.cc", "-o", bridge], work, "compile-bridge", env)
        common_objects.append(bridge)
        report["shared_object_bytes"] = {path.name: sha(path) for path in common_objects}
        cubins = {}
        for label, borrowed in (("control", 0), ("borrowed", 1)):
            directory = work / label
            directory.mkdir()
            prefix = directory / "sdk"
            (prefix / "lib").mkdir(parents=True)
            (prefix / "include").symlink_to(sdk / "include", target_is_directory=True)
            # RT is the only reused library. No product Ops/CCL/sampling DSO is linked.
            for rtlib in (sdk / "lib").glob("libinfinirt.so*"):
                (prefix / "lib" / rtlib.name).symlink_to(rtlib.resolve())
            provider = directory / "provider.o"
            command([cuda / "bin/nvcc", *cuda_flags, *defines, *include,
                     f"-DEXPERIMENT_BORROWED={borrowed}", "-c", here / "provider.cu",
                     "-o", provider], directory, "compile-provider", env)
            library = prefix / "lib/libinfiniops.so"
            command([options.compiler, "-shared", "-fopenmp", *common_objects, provider,
                     "-L" + str(prefix / "lib"), "-linfinirt",
                     "-L" + str(cuda / "lib64"), "-lcudart", "-Wl,-soname,libinfiniops.so",
                     "-Wl,-rpath,$ORIGIN", "-Wl,-z,defs", "-o", library], directory, "link", env)
            runenv = dict(env, LD_LIBRARY_PATH=f"{prefix / 'lib'}:{cuda / 'lib64'}")
            command(["ldd", library], directory, "loaded-libraries", runenv)
            command(["readelf", "-d", library], directory, "dynamic-section", runenv)
            extracted = directory / "device-code"
            extracted.mkdir()
            command([cuda / "bin/cuobjdump", "--extract-elf", "all", library],
                    extracted, "extract-cubin", env)
            hashes = sorted(sha(path) for path in extracted.glob("*.cubin"))
            if not hashes:
                raise ValueError("no extracted CUDA cubin")
            cubins[label] = hashes
            command([cuda / "bin/cuobjdump", "--dump-sass", library], directory, "device-sass", env)
            report["artifacts"][label] = {"sdk": str(prefix), "dso_sha256": sha(library),
                                           "provider_object_sha256": sha(provider), "cubin_sha256": hashes}
            binary = directory / "correctness"
            command([options.compiler, "-std=c++17", "-O3", "-DNDEBUG",
                     "-D_GLIBCXX_USE_CXX11_ABI=0", *include, here / "correctness.cc",
                     "-L" + str(prefix / "lib"), "-Wl,-rpath," + str(prefix / "lib"),
                     "-linfiniops", "-linfinirt", "-L" + str(cuda / "lib64"), "-lcudart",
                     "-o", binary], directory, "compile-correctness", env)
            command([binary, "cpu"], directory, "correctness-cpu", runenv)
            command([binary, "gpu"], directory, "correctness-gpu", runenv)
        if cubins["control"] != cubins["borrowed"]:
            raise ValueError("CUDA cubin bytes differ: cannot isolate only host ABI")
        report["device_code_byte_identical"] = True
        # Product third control uses exactly the same public correctness program.
        directory = work / "product"
        directory.mkdir()
        binary = directory / "correctness"
        command([options.compiler, "-std=c++17", "-O3", "-DNDEBUG",
                 "-D_GLIBCXX_USE_CXX11_ABI=0", *include, here / "correctness.cc",
                 "-L" + str(sdk / "lib"), "-Wl,-rpath," + str(sdk / "lib"), "-linfiniops",
                 "-linfinirt", "-L" + str(cuda / "lib64"), "-lcudart", "-o", binary],
                directory, "compile-correctness", env)
        runenv = dict(env, LD_LIBRARY_PATH=f"{sdk / 'lib'}:{cuda / 'lib64'}")
        for device in ("cpu", "gpu"):
            command([binary, device], directory, f"correctness-{device}", runenv)
        if options.screen:
            # Frozen pair runner, fixed metrics/iterations/10 AB-BA pairs. Labels
            # "legacy"/"candidate" are runner slots, not claims about old SDKs.
            for comparison, first, second in (
                ("control-vs-borrowed", work / "control/sdk", work / "borrowed/sdk"),
                ("product-vs-control", sdk, work / "control/sdk"),
            ):
                for device in ("cpu", "gpu"):
                    command([sys.executable, source / "verification/tools/screen_lm_call_performance.py",
                             "--legacy-sdk", first, "--candidate-sdk", second,
                             "--cuda", cuda, "--source", source / "tests/bench_lm_call.cc",
                             "--work", work / f"{comparison}-{device}", "--cpu", "0",
                             "--device", device, "--pairs", "10"], work, f"screen-{comparison}-{device}", env)
        if sha(sdk / "lib/libinfiniops.so") != R7_DSO:
            raise ValueError("frozen product changed during experiment")
        report["status"] = "EXPERIMENT_COMPLETE" if options.screen else "CORRECTNESS_COMPLETE"
    except BaseException as error:
        report["status"] = "FAIL"
        report["error"] = repr(error)
        raise
    finally:
        write(work / "report.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "sdk", "work", "cuda"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--compiler", default="g++")
    parser.add_argument("--screen", action="store_true")
    run(parser.parse_args())
