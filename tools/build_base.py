#!/usr/bin/env python3
"""Rebuild one pinned integration profile. A build receipt never certifies device execution."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from string import Template
import subprocess
import sys
import sysconfig
import zipfile

if __package__:
    from .lm_wheel import PACKAGED_DEPS, REQUIRED_DEPS, check_payload
else:
    from lm_wheel import PACKAGED_DEPS, REQUIRED_DEPS, check_payload

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "profiles/base"
LOCK = BASE / "products.lock.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def check(path, expected):
    if not path.is_file() or digest(path) != expected:
        raise ValueError(f"missing or changed locked input: {path}")


def recipe_file(name):
    return BASE / (name.replace("/", "-") + ".json")


def parameters(recipe):
    return set(re.findall(r"\$\{(\w+)\}", json.dumps(recipe))) - {"sdk", "source"}


def configure(recipe, source, build, paths):
    return ["cmake", "-G", recipe["generator"], "-S", str(source), "-B", str(build),
            *(f"-D{k}={Template(v).substitute(paths)}" for k, v in recipe["cmake"].items())]


def catalog_hash(files):
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def check_generated(include, product):
    files = {p.name: digest(p) for p in (include / "contracts").glob("*.contract.json")}
    if len(files) != product["contract_count"] or catalog_hash(files) != product["contracts_sha256"]:
        raise ValueError("contract inventory differs from the frozen SDK")
    if f'#define INFINIOPS_SDK_LIBSTDCXX_ABI {product["abi"]}' not in (
            include / "abi_config.h").read_text().splitlines():
        raise ValueError("compiler ABI differs from the frozen SDK")
    return files


def git(path, *args):
    return subprocess.check_output(["git", "-C", path, *args], text=True).strip()


def checkout_identity(path, expected=None):
    if Path(git(path, "rev-parse", "--show-toplevel")).resolve() != path.resolve():
        raise ValueError(f"expected a checkout root: {path}")
    head = git(path, "rev-parse", "HEAD")
    if expected and head != expected:
        raise ValueError(f"{path}: expected {expected}, found {head}")
    if git(path, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError(f"build from a clean checkout: {path}")
    if any(line[0] in "-+U" for line in git(path, "submodule", "status", "--recursive").splitlines()):
        raise ValueError(f"populate the exact pinned submodules in {path}")
    return head


def check_tensor_cache(build, sdk, abi):
    expected = {
        "USE_INFINIOPS_KERNELS": "ON",
        "INFINIOPS_INCLUDE_DIR": (sdk / "include").as_posix(),
        "INFINIOPS_LIBRARY": (sdk / "lib/libinfiniops.so").as_posix(),
        "INFINIOPS_CXX11_ABI": str(abi),
    }
    lines = (build / "CMakeCache.txt").read_text().splitlines()
    for key, value in expected.items():
        actual = [line.partition("=")[2] for line in lines if line.startswith(key + ":")]
        if actual != [value]:
            raise ValueError(f"InfiniTensor {key}: expected {value}, found {actual}")
    if not (sdk / "include/infini/ops.h").is_file():
        raise ValueError("Missing candidate legacy header infini/ops.h")


def check_lm_wheel(wheel, sdk, dependencies, python_stage):
    expected = {"lib/libinfiniops.so": digest(sdk / "lib/libinfiniops.so")}
    if not set(REQUIRED_DEPS).issubset(dependencies):
        raise ValueError("Incomplete LM runtime lock")
    for name in PACKAGED_DEPS:
        if name in dependencies:
            expected["lib/" + name] = dependencies[name]
    with zipfile.ZipFile(wheel) as archive:
        extension, native = check_payload(archive, expected)
    for name in (extension, "infinilm/_lib/libinfinilm_runtime.so"):
        check(python_stage / name, native[name])


def trace_environment(env):
    # The fixed Linux toolchains use GNU ld or LLD. Both print the resolved
    # file behind each -l argument, including libraries dropped by --as-needed.
    return dict(env, LDFLAGS=(env.get("LDFLAGS", "") + " -Wl,--trace").strip())


def dynamic_names(path, tag):
    result = subprocess.run(["readelf", "-d", str(path)], env=dict(os.environ, LC_ALL="C"),
                            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    return set(re.findall(r"\(" + tag + r"\)[^\n]*\[([^\]]+)\]", result.stdout))


def verify_link_inputs(build, log, outputs, locked, *, required, aliases=None):
    """Bind declared SHA-256 values to linker-resolved ELFs, not to -L search paths."""
    aliases = aliases or {}
    if not set(aliases.values()) <= required or not required <= locked.keys():
        raise ValueError("All direct link inputs must be locked")
    def match(name):
        name = Path(name).name
        if name in aliases:
            return aliases[name]
        if name in locked:
            return name
        # Versioned SONAMEs (including toolkit symlinks) may differ from -l names.
        return next((key for key in locked if name.startswith(key + ".")), None)

    needed = set(required)
    for binary in outputs:
        for item in dynamic_names(binary, "NEEDED"):
            if key := match(item):
                needed.add(key)

    resolved = {}
    seen = set()
    for line in log.read_text(errors="replace").splitlines():
        name = line.strip()
        if not re.search(r"\.so(?:\.[\w.+-]+)?$", name):
            continue
        path = build / name
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        with path.open("rb") as f:
            if f.read(4) != b"\x7fELF":  # GNU ld may also trace linker scripts
                continue
        real = path.resolve(strict=True)
        names = {path.name, real.name} | dynamic_names(real, "SONAME")
        for key in {match(item) for item in names} - {None}:
            check(real, locked[key])
            resolved[key] = locked[key]
    if missing := needed - resolved.keys():
        raise ValueError(f"Missing actual link inputs for {sorted(missing)} in {log}")
    return resolved


def traced_build(run, command, log, **kwargs):
    with log.open("w") as stream:
        try:
            run(command, stdout=stream, stderr=subprocess.STDOUT, **kwargs)
        except subprocess.CalledProcessError:
            print(f"Build failed. See {log}", file=sys.stderr)
            raise


def framework(args, product, recipe, paths, run):
    source, out, sdk = args.framework, args.out, Path(paths["sdk"])
    revision = product["framework_revision"]
    checkout_identity(source, revision)
    env = dict(os.environ, INFINI_ROOT=str(sdk), INFINILM_CXX11_ABI=str(product["abi"]),
               LD_LIBRARY_PATH=os.pathsep.join([str(sdk / "lib"), paths["rt"] + "/lib",
                                                os.environ.get("LD_LIBRARY_PATH", "")]).rstrip(":"))
    if "framework" in recipe:
        build = out / "tensor"
        spec = recipe["framework"]
        run(configure(spec, source, build, paths), env=trace_environment(env))
        check_tensor_cache(build, sdk, product["abi"])
        targets = ["--target", *spec["targets"]] if spec["targets"] else []
        log = out / "tensor-link.log"
        traced_build(run, ["cmake", "--build", build, "-j", str(args.jobs), *targets], log, env=env)
        check_tensor_cache(build, sdk, product["abi"])
        products = [build / "libInfiniTensor.so", *build.glob("backend.*.so")]
        if len(products) != 2:
            raise ValueError("expected exactly one Tensor Python extension")
        ops = "libinfiniops.so"
        locked = {**product["dependencies"], ops: digest(sdk / "lib" / ops)}
        write(out / "tensor-linked.json",
              verify_link_inputs(build, log, products, locked, required={ops}))
    else:
        # Xmake and wheel packaging write beside their sources. Stage only tracked
        # files, including the pinned submodules, in the isolated output tree.
        stage = out / "lm"
        for name in git(source, "ls-files", "--recurse-submodules", "-z").split("\0"):
            if name:
                dst = stage / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source / name, dst, follow_symlinks=False)

        def lm(*argv):
            run(list(argv), cwd=stage, env=env)

        lm("xmake", "f", "-y", "-m", "release", "--cxx11-abi=" + str(product["abi"]),
           "--includedirs=" + sysconfig.get_path("include"), "--policies=package.precompiled:n,network.mode:private")
        for target in ("infinilm_runtime", "_infinilm"):
            lm("xmake", "build", "-j", str(args.jobs), target)
            lm("xmake", "install", target)
        lm(sys.executable, "-m", "pip", "wheel", "--no-build-isolation", "--no-deps",
           "--no-index", "--wheel-dir", str(out / "dist"), ".")
        products = list((out / "dist").glob("*.whl"))
        if len(products) != 1:
            raise ValueError("expected exactly one LM wheel")
        check_lm_wheel(products[0], sdk, product["dependencies"], stage / "python")
    checkout_identity(source, revision)
    return {str(p.relative_to(out)): digest(p) for p in products}


def verify_libraries(product, paths, sdk, lm):
    """Check named inputs. Actual loader identity still requires a runtime test."""
    verified = {}
    for name, expected in product["dependencies"].items():
        if lm and name in PACKAGED_DEPS:
            path = sdk / "lib" / name
        elif name == "libinfinirt.so":
            path = Path(paths["rt"]) / "lib" / name
        else:
            location = paths.get("libraries", {}).get(name)
            if not location or not Path(location).is_absolute():
                raise ValueError(f"provide libraries.{name} as an absolute file path")
            path = Path(location)
        check(path, expected)
        verified[name] = expected
    return verified


def build(args, product, recipe):
    paths = read(args.inputs)
    selected = recipe if args.framework else {"cmake": recipe["cmake"]}
    required = parameters(selected)
    for key in sorted(required):
        if key not in paths or not Path(paths[key]).is_absolute() or not Path(paths[key]).exists():
            raise ValueError(f"expected an existing absolute path for {key}")
    out = args.out
    sdk, work = out / "sdk", out / "build"
    paths.update(source=str(ROOT), sdk=str(sdk))
    check(Path(paths["rt"]) / "lib/libinfinirt.so", product["dependencies"]["libinfinirt.so"])
    commit = None if args.configure_only else checkout_identity(ROOT)
    out.mkdir(parents=True)
    commands = []

    def run(command, **kwargs):
        command = [os.fspath(arg) for arg in command]
        commands.append(command)
        write(out / "commands.json", commands)
        subprocess.run(command, check=True, **kwargs)

    run(configure(recipe, ROOT, work, paths) + [f"-DCMAKE_INSTALL_PREFIX={sdk}", "-DCMAKE_INSTALL_LIBDIR=lib"],
        env=trace_environment(os.environ))
    contracts = check_generated(work / "generated/include/infini/ops", product)
    if args.configure_only:
        print("CONFIGURED", args.profile, "ABI", product["abi"], "contracts", len(contracts))
        return
    # Use a dependency-only prefix, never an overlay of a prior Ops installation.
    if args.dependencies:
        if any((args.dependencies / p).exists() or (args.dependencies / p).is_symlink() for p in
               ("lib/libinfiniops.so", "include/infini/ops", "include/infini/ops.h", "share/InfiniOps",
                "lib/cmake/InfiniOps")):
            raise ValueError("dependency prefix already contains InfiniOps")
        # Never let installation traverse a directory symlink back into the input.
        for directory in args.dependencies.rglob("*"):
            if directory.is_symlink() and not directory.is_file():
                raise ValueError(f"dependency prefix contains a non-file link: {directory}")
        shutil.copytree(args.dependencies, sdk, symlinks=False)
    verified = verify_libraries(product, paths, sdk, args.profile.endswith("/lm"))
    log = out / "sdk-link.log"
    traced_build(run, ["cmake", "--build", work, "-j", str(args.jobs)], log)
    linked = verify_link_inputs(work, log, [work / "libinfiniops.so"], verified,
                                required={"libinfinirt.so", *recipe.get("direct_libraries", [])},
                                aliases=recipe.get("link_aliases"))
    run(["cmake", "--install", work])
    check_generated(sdk / "include/infini/ops", product)
    release = sdk / "share/InfiniOps/release"
    release.mkdir()
    assembly = work / "generated"
    for name in ("catalog.cc", "provider_assembly.cc", "product_registry.cc"):
        shutil.copyfile(assembly / name, release / name)
    write(release / "recipe.json", recipe)
    write(release / "buildinfo.json", {
        "product": args.profile, "git": commit, "abi": product["abi"], "contracts": contracts,
        "lock_sha256": digest(LOCK), "framework_revision": product["framework_revision"],
        "verified_input_libraries": verified, "verified_link_libraries": linked,
        "required_toolchain": product["toolchain"],
        "recipe_sha256": digest(recipe_file(args.profile)),
        "status": "built_without_device_qualification",
    })
    receipt = {"git": commit, "profile": args.profile, "device_qualified": False,
               "ops_sha256": digest(sdk / "lib/libinfiniops.so")}
    if args.framework:
        receipt["framework"] = framework(args, product, recipe, paths, run)
        if "framework" in recipe:
            receipt["tensor_linked_libraries"] = read(out / "tensor-linked.json")
    checkout_identity(ROOT, commit)
    verify_libraries(product, paths, sdk, args.profile.endswith("/lm"))
    check(sdk / "lib/libinfiniops.so", receipt["ops_sha256"])
    write(out / "receipt.json", receipt)


def main():
    products = read(LOCK)["products"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=sorted(products))
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dependencies", type=Path, help="dependency-only LM SDK prefix")
    parser.add_argument("--framework", type=Path, help="clean recursive framework checkout")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--configure-only", action="store_true")
    args = parser.parse_args()
    recipe = read(recipe_file(args.profile))
    if not args.inputs and not args.out:
        template = {key: "" for key in sorted(parameters(recipe))}
        provided = {"libinfinirt.so"}
        if args.profile.endswith("/lm"):
            provided.update(PACKAGED_DEPS)
        template["libraries"] = {name: "" for name in products[args.profile]["dependencies"]
                                 if name not in provided}
        print(json.dumps(template, indent=2))
        return
    if not args.inputs or not args.out or args.jobs < 1 or (args.configure_only and args.framework):
        parser.error("provide --inputs and --out, positive jobs, and select one build mode")
    if not args.configure_only and args.profile.endswith("/lm") and not args.dependencies:
        parser.error("building a full LM SDK requires --dependencies (RT, CCL and recipe libraries)")
    args.out = args.out.resolve()
    if args.framework:
        args.framework = args.framework.resolve()
    for protected in (ROOT, args.framework, args.dependencies):
        if protected and (args.out == protected.resolve() or protected.resolve() in args.out.parents):
            parser.error("use a new output directory outside the inputs")
    build(args, products[args.profile], recipe)


if __name__ == "__main__":
    main()
