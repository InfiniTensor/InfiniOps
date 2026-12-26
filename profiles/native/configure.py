"""Configure the native operator packages against an installed InfiniRT."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
from string import Template
import subprocess
import sys


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1]


def platform_options(target, inputs, env):
    options = {}
    # Only frozen packages are listed. Ordinary operator sources belong to
    # the platform's automatically discovered implementation trees.
    manifest = HERE / ("dtk.packages" if target == "hygon" else target + ".packages")
    packages = manifest.read_text().splitlines()
    preload = []
    if target == "nvidia":
        options = json.loads((HERE / "nvidia.json").read_text())
        cuda = env["CUDA_HOME"]
        options.update(CUDAToolkit_ROOT=cuda, CMAKE_CUDA_COMPILER=cuda + "/bin/nvcc",
                       INFINIOPS_CUDNN_ROOT=env["CUDNN_ROOT"])
    elif target == "metax":
        preset = json.loads((HERE / "metax.json").read_text())
        roots = dict(env, OUT=str(Path.cwd()))
        for key in ("PIN_BASE", "PIN_SERVE", "PIN_SILU", "PIN_SOFTMAX"):
            roots[key] = str(inputs / key)
        options = {k: Template(v).substitute(roots) for k, v in preset.items()}
        mcdnn = Path("mcdnn-root")
        if not mcdnn.exists():
            mcdnn.symlink_to(env["MACA_PATH"])
        if not mcdnn.samefile(env["MACA_PATH"]):
            raise ValueError("mcdnn-root does not point to MACA_PATH")
    elif target == "hygon":
        dtk = env["DTK_ROOT"]
        cuda = dtk + "/cuda/cuda"
        env.update(DTKROOT=dtk, HYGON_FIXED_OPS=str(inputs), PATH=cuda + "/bin:" + env["PATH"])
        preload = ["-C", HERE / "hygon.cmake"]
        # DTK's driver shim exports the same SONAME as the physical CUDA
        # driver. Do not retain an unused driver dependency in libinfiniops.
        options.update(CMAKE_SHARED_LINKER_FLAGS="-Wl,--as-needed",
                       HYGON_DTK_MIOPEN_ROOT=dtk, HYGON_DTK_CUDA_ROOT=cuda,
                       CUDAToolkit_ROOT=cuda, CMAKE_CXX_COMPILER=cuda + "/bin/nvcc",
                       INFINIOPS_HYGON_ARCH="gfx936")
    elif target == "ascend":
        env["INFINI_ASCEND_INPUTS"] = str(inputs)
        preload = ["-C", HERE / "ascend.cmake"]
        options.update(INFINIOPS_ASCEND_VARLEN_TRAINING="ON",
                       INFINIOPS_ASCEND_GDR_CANN=env["ASCEND_HOME_PATH"],
                       INFINIOPS_ASCEND_ACLNN_CANN=env["ASCEND_TOOLKIT_LINK"],
                       INFINIOPS_ASCEND_ACLNN_PINNED_OPS=str(inputs / "fixed-1ca4777"))
    elif target == "cambricon":
        env.update(MLU_BUILD_ROOT=str(Path.cwd()), PINNED_OPS=str(inputs))
        preload = ["-C", HERE / "cambricon.cmake"]
    return options, packages, preload


def nvidia_flash_members(training, fused_norm):
    # Match DevelopmentTrees.cmake. Only replace the PRIMARY translation units
    # supplied by the optional packages. In particular keep the paged KV domain.
    providers = SOURCE / "providers"
    members = {
        file.relative_to(providers).as_posix()
        for entry in providers.glob("nvidia/*/ops/provider-package.cmake")
        for file in entry.parent.glob("*/*/*")
        if file.is_file() and file.suffix in {".cc", ".cxx", ".cpp", ".cu"}
    }
    replaced = {
        "nvidia/cuda/ops/attention/attention_with_kv_cache/native.cu",
        "nvidia/cuda/ops/attention/flash_attn_varlen_func/native.cu",
    }
    if training:
        replaced.add("nvidia/cuda/ops/attention/flash_attn_varlen_backward/native.cu")
    if fused_norm:
        replaced.add("nvidia/cuda/ops/normalization/fused_add_rms_norm/strided.cu")
    if not replaced <= members:
        raise ValueError(f"missing NVIDIA primary sources: {sorted(replaced - members)}")
    return sorted(members - replaced)


def nvidia_flash_archives(args):
    """Keep implicit training selection offline. Explicit builds may use FetchContent."""
    inputs = args.inputs.resolve()
    missing = [name for name in ("flash.tgz", "cutlass.tgz") if not (inputs / name).is_file()]
    if not (args.with_flash_attention or args.with_flash_backward):
        if not shutil.which("patch"):
            missing.append("patch executable")
        if missing:
            print(f"NVIDIA full-native: FlashAttention training unavailable (missing {', '.join(missing)}); "
                  "using native attention", file=sys.stderr)
    return None if missing else inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=["nvidia", "metax", "ascend", "hygon", "cambricon"])
    parser.add_argument("--rt-revision", required=True, help="Revision of the installed RT build")
    parser.add_argument("--rt", type=Path, default=Path("rt"))
    parser.add_argument("--inputs", type=Path, default=Path("inputs"))
    parser.add_argument("--build", type=Path, default=Path("bops"))
    parser.add_argument("--prefix", type=Path, default=Path("sdk-ops"))
    native = parser.add_mutually_exclusive_group()
    native.add_argument("--full-native", action="store_true",
                        help="Combine native operator and supplementary packages in a single SDK")
    native.add_argument("--supplement", action="store_true",
                        help="Test additional vendor packages separately from the primary inventory")
    adamw = parser.add_mutually_exclusive_group()
    adamw.add_argument("--with-adamw-cast", action="store_true",
                       help="Require the Cambricon AdamW and BF16 writeback device default")
    adamw.add_argument("--without-adamw-cast", action="store_true",
                       help="Keep Cambricon AdamW explicit-only even in the full native profile")
    parser.add_argument("--with-portable", action="store_true",
                        help="Build explicit-only host diagnostic implementations")
    parser.add_argument("--with-tuning", action="store_true",
                        help="Build the deployment profile selector and replay tuner")
    parser.add_argument("--with-train-compat", action="store_true",
                        help="Install the optional legacy NVIDIA training adapter")
    parser.add_argument("--with-flash-attention", action="store_true",
                        help="Build the NVIDIA FlashAttention inference and fused Add/RMSNorm packages")
    parser.add_argument("--with-flash-backward", action="store_true",
                        help="Also build NVIDIA packed variable-length backward kernels")
    parser.add_argument("--without-flash-attention", action="store_true",
                        help="Keep native attention even when the NVIDIA full profile has local FlashAttention inputs")
    parser.add_argument("--flash-dtypes", nargs="+", choices=["bf16", "fp16"],
                        help="Limit NVIDIA FlashAttention specializations (default both)")
    parser.add_argument("--flash-head-bins", nargs="+", choices=["32", "64", "96", "128", "192", "256"],
                        help="Limit rounded NVIDIA FlashAttention head widths (default all)")
    args = parser.parse_args()
    if args.with_portable and args.with_train_compat:
        parser.error("--with-portable requires legacy adapters to be disabled")
    if args.with_train_compat and args.target != "nvidia":
        parser.error("--with-train-compat requires NVIDIA")
    if args.without_flash_attention and (args.with_flash_attention or args.with_flash_backward):
        parser.error("--without-flash-attention conflicts with explicit FlashAttention packages")
    if (args.flash_dtypes or args.flash_head_bins) and not (args.with_flash_attention or args.with_flash_backward):
        parser.error("FlashAttention specializations require --with-flash-attention or --with-flash-backward")
    flash_archives = None
    if args.target == "nvidia" and not args.without_flash_attention and (
            args.full_native or args.with_flash_attention or args.with_flash_backward):
        flash_archives = nvidia_flash_archives(args)
        if flash_archives and not args.with_flash_attention:
            args.with_flash_backward = True
            print(f"NVIDIA: enabling FlashAttention forward and backward from {flash_archives}")
    if args.with_flash_backward:
        args.with_flash_attention = True
    if args.with_flash_attention and args.target != "nvidia":
        parser.error("--with-flash-attention selects NVIDIA provider packages")
    if args.supplement and args.with_flash_attention:
        parser.error("FlashAttention requires the primary or full native profile")
    if (args.with_adamw_cast or args.without_adamw_cast) and (
            args.target != "cambricon" or args.supplement):
        parser.error("AdamW cast selection requires the primary or full Cambricon profile")
    package_paths = []
    if args.with_adamw_cast or (
            args.target == "cambricon" and args.full_native and not args.without_adamw_cast):
        # Discovery already builds the VARIANT. The BANG tree checks cncc,
        # CNRT and InfiniRT compatibility before catalog generation.
        leaf = SOURCE / "providers/cambricon/bang/ops/optimizer/multi_tensor_adamw_cast"
        if (leaf / "fused.cc").is_file() and (leaf / "opt_in/package.json").is_file():
            package_paths.append(str(leaf / "opt_in"))
        elif args.with_adamw_cast:
            parser.error("missing Cambricon AdamW implementation or device policy")
        else:
            print("Cambricon full-native: AdamW implementation or policy missing, "
                  "leaving the training route disabled", file=sys.stderr)
    rt = args.rt.resolve(strict=True)
    env = dict(os.environ, RT_ROOT=str(rt), INFINI_RT_ROOT=str(rt))
    options, packages, preload = platform_options(args.target, args.inputs.resolve(), env)
    if args.supplement or args.full_native:
        manifest = HERE / (args.target + ".supplement.packages")
        if args.with_portable or args.with_train_compat:
            parser.error("native validation profiles cannot include diagnostics or adapters")
        if not manifest.is_file() and (args.supplement or args.target != "cambricon"):
            parser.error("missing supplementary native package manifest")
        extras = manifest.read_text().splitlines() if manifest.is_file() else []
        packages = extras if args.supplement else list(dict.fromkeys(packages + extras))
        if args.target == "ascend":
            for name in ("TRIANGULAR", "RANDOM_FILL"):
                options[f"INFINIOPS_ASCEND_{name}_CANN"] = env["ASCEND_TOOLKIT_LINK"]
                options[f"INFINIOPS_ASCEND_{name}_PINNED_OPS"] = str(args.inputs.resolve() / "fixed-1ca4777")
    if args.with_flash_attention:
        options["INFINIOPS_NVIDIA_FLASH_ARCHIVE_DIR"] = flash_archives or ""
        options["FETCHCONTENT_FULLY_DISCONNECTED"] = "OFF"
        options["INFINIOPS_NVIDIA_FLASH_TRAINING"] = "ON" if args.with_flash_backward else "OFF"
        options["INFINIOPS_NVIDIA_FLASH_TRAINING_USE_SELECTION"] = "ON" if (
            args.with_flash_backward and (args.flash_dtypes or args.flash_head_bins)) else "OFF"
        options["INFINIOPS_NVIDIA_FLASH_DTYPES"] = ";".join(args.flash_dtypes or ["fp16", "bf16"])
        options["INFINIOPS_NVIDIA_FLASH_HEAD_BINS"] = ";".join(
            args.flash_head_bins or ["32", "64", "96", "128", "192", "256"])
        packages.append("nvidia/flashattention/attention")
        # Preserve the inference recipe's Add/RMSNorm package. A full native
        # deployment opts into attention alone and retains its native norm.
        if not args.full_native:
            packages.append("nvidia/cuda/fused_add_rms_norm")
        packages.extend(nvidia_flash_members(args.with_flash_backward, not args.full_native))
    options.update(
        BUILD_TESTING="OFF", CMAKE_BUILD_TYPE="Release", CMAKE_INSTALL_LIBDIR="lib",
        CMAKE_INSTALL_PREFIX=args.prefix.resolve(), InfiniRT_DIR=rt / "lib/cmake/InfiniRT",
        INFINIOPS_ENABLE_LEGACY="OFF", INFINIOPS_ENABLE_LM_COMPAT="OFF",
        INFINIOPS_ENABLE_BUILTIN_CPU="OFF",
        INFINIOPS_ENABLE_PORTABLE="ON" if args.with_portable else "OFF",
        INFINIOPS_ENABLE_TUNING="ON" if args.with_tuning else "OFF",
        INFINIOPS_PINNED_RT_REVISION=args.rt_revision,
        INFINIOPS_PINNED_RT_SHA256=hashlib.sha256((rt / "lib/libinfinirt.so").read_bytes()).hexdigest(),
        INFINIOPS_ALL_CONTRACTS="ON",
        INFINIOPS_DISCOVER_PLATFORM="" if args.supplement or args.with_flash_attention else args.target,
        INFINIOPS_PLATFORM_PACKAGES=";".join(packages),
        INFINIOPS_PACKAGE_PATHS=";".join(package_paths),
    )
    if args.with_train_compat:
        options.update(INFINIOPS_ENABLE_LEGACY="ON", INFINIOPS_ENABLE_TRAIN_COMPAT="ON")
    subprocess.run(["cmake", "-S", SOURCE, "-B", args.build, *preload,
                    *[f"-D{k}={v}" for k, v in options.items()]], env=env, check=True)


if __name__ == "__main__":
    main()
