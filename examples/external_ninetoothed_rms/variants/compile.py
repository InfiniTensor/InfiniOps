"""Build the FP32 RMS row ABI of ../providers/row.h on a matching CUDA worker."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from generate import lower
import triton


def digest(data):
    return hashlib.sha256(data).hexdigest()


def compile_rows(args):
    versions = {name: importlib.metadata.version(name) for name in ("ninetoothed", "triton")}
    if versions != {"ninetoothed": "0.26.0", "triton": "3.4.0"}:
        raise ValueError("requires ninetoothed 0.26.0 and triton 3.4.0")
    target = triton.runtime.driver.active.get_current_target()
    if target.backend != "cuda" or target.arch != args.arch:
        raise ValueError("build worker differs from the requested CUDA target")
    lines = ["#pragma once", "namespace nine {",
             "struct Image { unsigned width, threads, shared, capability; const unsigned char *code; };"]
    manifest = dict(toolchain=versions, arch=args.arch, workspace=0, fp_fusion=False,
                    abi="eps:f32 w:ptr rows:i64 x:ptr rows:i64 sx:i64 y:ptr rows:i64 sy:i64 scratch:ptr",
                    images=[])
    for file in args.files:
        path = ROOT / file
        impl = runpy.run_path(str(path))
        warps = impl["WARPS"]
        if type(warps) is not int or warps not in (1, 2, 4, 8):
            raise ValueError("WARPS must be 1, 2, 4 or 8")
        entry = "nine_variant_" + path.stem
        images = []
        for width in args.widths:
            code, shared = lower(impl["norm"], entry, width, target, warps)
            symbol = f"image_{entry}_{width}"
            lines.append(f"alignas(8) inline constexpr unsigned char {symbol}[] = {{")
            for i in range(0, len(code), 24):
                lines.append(",".join(map(str, code[i:i + 24])) + ",")
            lines.append("};")
            threads = warps * target.warp_size
            images.append(f"{{{width},{threads},{shared},{target.arch},{symbol}}},")
            manifest["images"].append(dict(entry=entry, width=width, shared=shared, threads=threads,
                                            source=digest(path.read_bytes()), cubin=digest(code)))
        lines += [f"inline constexpr Image {entry}[] = {{", *images, "};"]
    lines.append("}")
    header = ("\n".join(lines) + "\n").encode()
    manifest["header"] = digest(header)
    data = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    if args.lock and digest(data) != args.lock:
        raise ValueError("NineToothed image manifest differs from the reviewed build")
    (args.output / "manifest.json").write_bytes(data)
    (args.output / "nine_bundle.h").write_bytes(header)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("arch", type=int)
    parser.add_argument("lock")
    parser.add_argument("widths", nargs="+", type=int)
    parser.add_argument("--files", nargs="+", required=True)
    compile_rows(parser.parse_args())
