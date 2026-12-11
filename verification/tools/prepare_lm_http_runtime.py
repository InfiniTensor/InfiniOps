#!/usr/bin/env python3
"""Install publisher-verified validation dependencies beside the fixed LM environment."""

import argparse
import importlib.metadata
import platform
from pathlib import Path
import re
import subprocess
import sys
import urllib.parse
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_lm_async_service import load_benchmark, read, require, write


def prepare(lock, base, runner, output, profile="http"):
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    benchmark = load_benchmark(runner)
    packages = read(lock)["packages"]
    env = read(base)
    require(sys.platform == "linux" and platform.machine() == "x86_64"
            and sys.version_info[:2] == (3, 12), "Wrong overlay platform")
    require(benchmark.sha256_file(sys.executable) == env["python_sha256"], "Frozen Python changed")
    original = {canonicalize_name(p["name"]): p["version"] for p in env["packages"]}
    require(not set(packages).intersection(original), "Overlay dependencies would replace a base package")
    versions = {**original, **{name: item["version"] for name, item in packages.items()}}
    for name, item in packages.items():
        for expression in item["requirements"]:
            req = Requirement(expression)
            if req.marker and not req.marker.evaluate({"extra": ""}):
                continue
            actual = versions.get(canonicalize_name(req.name))
            require(actual is not None and req.specifier.contains(actual),
                    f"Unsatisfied dependency for {name}: {req}")
    output.mkdir()
    wheelhouse = output / "wheelhouse"
    wheelhouse.mkdir()
    lines = []
    for name, item in packages.items():
        url = urllib.parse.urlsplit(item["url"])
        filename = item["filename"]
        pytorch = profile == "vision" and name in {"torch", "torchvision"}
        host = "download-r2.pytorch.org" if pytorch else "files.pythonhosted.org"
        max_size = 300_000_000 if pytorch else 25_000_000
        require(url.scheme == "https" and url.netloc == host
                and Path(filename).name == filename and filename.endswith(".whl")
                and urllib.parse.unquote(url.path.rsplit("/", 1)[-1]) == filename
                and (not pytorch or (
                    url.path.startswith("/whl/cpu/") and item["version"].endswith("+cpu")
                    and filename == f"{name}-{item['version']}-cp312-cp312-manylinux_2_28_x86_64.whl"
                ))
                and re.fullmatch(r"[0-9a-f]{64}", item["sha256"])
                and type(item["size"]) is int and 0 < item["size"] <= max_size,
                f"Invalid official wheel entry: {name}")
        artifact = wheelhouse / filename
        with urllib.request.urlopen(item["url"], timeout=45) as response, artifact.open("xb") as stream:
            origin = urllib.parse.urlsplit(response.geturl())
            require(origin.scheme == "https" and origin.netloc == host, "Wheel download origin changed")
            size = 0
            for data in iter(lambda: response.read(1024 * 1024), b""):
                size += len(data)
                require(size <= item["size"], f"Wrong byte count for {name}")
                stream.write(data)
        require(size == item["size"], f"Wrong byte count for {name}")
        require(benchmark.sha256_file(artifact) == item["sha256"], f"Wheel SHA-256 mismatch for {name}")
        lines.append(f"{name}=={item['version']} --hash=sha256:{item['sha256']}")
    requirements = output / "requirements.txt"
    requirements.write_text("\n".join(lines) + "\n", encoding="utf-8")
    target = output / "site"
    log = output / "install.log"
    with log.open("x") as stream:
        code = subprocess.run(
            [sys.executable, "-I", "-B", "-m", "pip", "--isolated", "install",
             "--no-index", "--find-links", str(wheelhouse), "--require-hashes", "--no-deps",
             "--no-compile", "--target", str(target), "-r", str(requirements)],
            cwd=output, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, timeout=240,
        ).returncode
    require(code == 0, f"Offline overlay installation failed: {log}")
    actual = {canonicalize_name(dist.metadata["Name"]): dist.version
              for dist in importlib.metadata.distributions(path=[str(target)])}
    require(actual == {name: item["version"] for name, item in packages.items()},
            "Unexpected or missing overlay wheels")
    files = benchmark.tree_manifest(target)
    report = {
        "status": f"{profile.upper()}_RUNTIME_OVERLAY_VERIFIED", "site": str(target), "packages": actual,
        "wheel_lock_sha256": benchmark.sha256_file(lock), "install_log_sha256": benchmark.sha256_file(log),
        "frozen_base_sha256": benchmark.sha256_file(base), "files": files,
        "manifest_sha256": benchmark.manifest_digest(files),
    }
    write(output / "overlay.lock.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lock", "base", "runner", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--profile", choices=("http", "vision"), default="http")
    args = parser.parse_args()
    prepare(args.lock.resolve(), args.base.resolve(), args.runner.resolve(), args.output.resolve(), args.profile)


if __name__ == "__main__":
    main()
