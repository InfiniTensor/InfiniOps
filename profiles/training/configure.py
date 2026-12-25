"""Configure the native training packages against an installed InfiniRT."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from string import Template
import subprocess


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
                        help="Combine native training and supplementary packages in a single SDK")
    native.add_argument("--supplement", action="store_true",
                        help="Test additional vendor packages separately from the training inventory")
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
    args = parser.parse_args()
    if args.with_portable and args.with_train_compat:
        parser.error("--with-portable requires legacy adapters to be disabled")
    if args.with_train_compat and args.target != "nvidia":
        parser.error("--with-train-compat requires NVIDIA")
    if args.with_flash_backward:
        args.with_flash_attention = True
    if args.with_flash_attention and args.target != "nvidia":
        parser.error("--with-flash-attention selects NVIDIA provider packages")
    rt = args.rt.resolve(strict=True)
    env = dict(os.environ, RT_ROOT=str(rt), INFINI_RT_ROOT=str(rt))
    options, packages, preload = platform_options(args.target, args.inputs.resolve(), env)
    if args.supplement or args.full_native:
        manifest = HERE / (args.target + ".supplement.packages")
        if args.with_portable or args.with_train_compat or args.with_flash_attention:
            parser.error("native validation profiles cannot include diagnostics, adapters or optional FlashAttention")
        if not manifest.is_file() and (args.supplement or args.target != "cambricon"):
            parser.error("missing supplementary native package manifest")
        extras = manifest.read_text().splitlines() if manifest.is_file() else []
        packages = extras if args.supplement else list(dict.fromkeys(packages + extras))
        if args.target == "ascend":
            for name in ("TRIANGULAR", "RANDOM_FILL"):
                options[f"INFINIOPS_ASCEND_{name}_CANN"] = env["ASCEND_TOOLKIT_LINK"]
                options[f"INFINIOPS_ASCEND_{name}_PINNED_OPS"] = str(args.inputs.resolve() / "fixed-1ca4777")
    if args.with_flash_attention:
        options["FETCHCONTENT_FULLY_DISCONNECTED"] = "OFF"
        if args.with_flash_backward:
            options["INFINIOPS_NVIDIA_FLASH_TRAINING"] = "ON"
        packages.extend(["nvidia/flashattention/attention", "nvidia/cuda/fused_add_rms_norm"])
    options.update(
        BUILD_TESTING="OFF", CMAKE_BUILD_TYPE="Release", CMAKE_INSTALL_LIBDIR="lib",
        CMAKE_INSTALL_PREFIX=args.prefix.resolve(), InfiniRT_DIR=rt / "lib/cmake/InfiniRT",
        INFINIOPS_ENABLE_LEGACY="OFF", INFINIOPS_ENABLE_LM_COMPAT="OFF",
        INFINIOPS_ENABLE_BUILTIN_CPU="OFF",
        INFINIOPS_ENABLE_PORTABLE="ON" if args.with_portable else "OFF",
        INFINIOPS_ENABLE_TUNING="ON" if args.with_tuning else "OFF",
        INFINIOPS_PINNED_RT_REVISION=args.rt_revision,
        INFINIOPS_PINNED_RT_SHA256=hashlib.sha256((rt / "lib/libinfinirt.so").read_bytes()).hexdigest(),
        INFINIOPS_ALL_CONTRACTS="ON", INFINIOPS_DISCOVER_PLATFORM="" if args.supplement else args.target,
        INFINIOPS_PLATFORM_PACKAGES=";".join(packages),
        INFINIOPS_PACKAGE_PATHS="",
    )
    if args.with_train_compat:
        options.update(INFINIOPS_ENABLE_LEGACY="ON", INFINIOPS_ENABLE_TRAIN_COMPAT="ON")
    subprocess.run(["cmake", "-S", SOURCE, "-B", args.build, *preload,
                    *[f"-D{k}={v}" for k, v in options.items()]], env=env, check=True)


if __name__ == "__main__":
    main()
