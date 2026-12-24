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
    packages = []
    preload = []
    if target == "nvidia":
        options = json.loads((HERE / "nvidia.json").read_text())
        cuda = env["CUDA_HOME"]
        options.update(CUDAToolkit_ROOT=cuda, CMAKE_CUDA_COMPILER=cuda + "/bin/nvcc",
                       INFINIOPS_CUDNN_ROOT=env["CUDNN_ROOT"])
        packages = ["nvidia/cuda/gelu", "nvidia/cuda/gelu_backward",
                    "nvidia/cuda/layer_norm_training", "nvidia/cuda/gated_delta_rule", "nvidia/cuda/sub_integer",
                    "nvidia/cuda/mul_integer", "nvidia/cuda/stable_sort", "nvidia/cuda/mask_indices",
                    "nvidia/cuda/mask_predicates", "nvidia/cuda/sigmoid",
                    "nvidia/cuda/gate_training",
                    "nvidia/cuda/floor_divide_integer_scalar"]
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
        packages = ["metax/maca/gelu_backward", "metax/maca/layer_norm_training",
                    "metax/maca/sub_integer", "metax/maca/mul_integer",
                    "metax/maca/stable_sort", "metax/maca/mask_indices",
                    "metax/maca/mask_predicates", "metax/maca/triangular", "metax/maca/gate_training",
                    "metax/maca/vocab_cross_entropy",
                    "metax/maca/floor_divide_integer_scalar",
                    "metax/maca/gated_delta_rule", "metax/maca/cast_accumulate"]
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
                       INFINIOPS_HYGON_ARCH="gfx936",
                       INFINIOPS_PLATFORM_PACKAGES=";".join((HERE / "dtk.packages").read_text().splitlines()))
    elif target == "ascend":
        env["INFINI_ASCEND_INPUTS"] = str(inputs)
        preload = ["-C", HERE / "ascend.cmake"]
        options.update(INFINIOPS_ASCEND_VARLEN_TRAINING="ON",
                       INFINIOPS_ASCEND_GDR_CANN=env["ASCEND_HOME_PATH"])
        packages = ["ascend/ascendc/gated_delta_training"]
    elif target == "cambricon":
        env.update(MLU_BUILD_ROOT=str(Path.cwd()), PINNED_OPS=str(inputs))
        preload = ["-C", HERE / "cambricon.cmake"]
        packages = ["cambricon/bang/" + op for op in (
            "gated_delta_rule", "gate_training", "integer_pointwise", "layer_norm_training",
            "line_ops", "predicates", "stable_sort", "vocab_cross_entropy")]
    return options, packages, preload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=["nvidia", "metax", "ascend", "hygon", "cambricon"])
    parser.add_argument("--rt-revision", required=True, help="Revision of the installed RT build")
    parser.add_argument("--rt", type=Path, default=Path("rt"))
    parser.add_argument("--inputs", type=Path, default=Path("inputs"))
    parser.add_argument("--build", type=Path, default=Path("bops"))
    parser.add_argument("--prefix", type=Path, default=Path("sdk-ops"))
    parser.add_argument("--with-flash-attention", action="store_true",
                        help="Build the NVIDIA FlashAttention inference and fused Add/RMSNorm packages")
    parser.add_argument("--with-flash-backward", action="store_true",
                        help="Also build NVIDIA packed variable-length backward kernels")
    args = parser.parse_args()
    if args.with_flash_backward:
        args.with_flash_attention = True
    if args.with_flash_attention and args.target != "nvidia":
        parser.error("--with-flash-attention selects NVIDIA provider packages")
    rt = args.rt.resolve(strict=True)
    env = dict(os.environ, RT_ROOT=str(rt), INFINI_RT_ROOT=str(rt))
    options, packages, preload = platform_options(args.target, args.inputs.resolve(), env)
    if args.with_flash_attention:
        options["FETCHCONTENT_FULLY_DISCONNECTED"] = "OFF"
        if args.with_flash_backward:
            options["INFINIOPS_NVIDIA_FLASH_TRAINING"] = "ON"
        packages.extend(["nvidia/flashattention/attention", "nvidia/cuda/fused_add_rms_norm"])
    contracts = SOURCE / "contracts"
    options.update(
        BUILD_TESTING="OFF", CMAKE_BUILD_TYPE="Release", CMAKE_INSTALL_LIBDIR="lib",
        CMAKE_INSTALL_PREFIX=args.prefix.resolve(), InfiniRT_DIR=rt / "lib/cmake/InfiniRT",
        INFINIOPS_ENABLE_LEGACY="OFF", INFINIOPS_ENABLE_LM_COMPAT="OFF",
        INFINIOPS_ENABLE_BUILTIN_CPU="OFF",
        INFINIOPS_PINNED_RT_REVISION=args.rt_revision,
        INFINIOPS_PINNED_RT_SHA256=hashlib.sha256((rt / "lib/libinfinirt.so").read_bytes()).hexdigest(),
        INFINIOPS_PUBLIC_CONTRACTS=";".join(sorted(
            p.relative_to(contracts).with_suffix("").as_posix() for p in contracts.rglob("*.json"))),
        INFINIOPS_PACKAGE_PATHS=";".join(str(SOURCE / "providers" / p) for p in packages),
    )
    subprocess.run(["cmake", "-S", SOURCE, "-B", args.build, *preload,
                    *[f"-D{k}={v}" for k, v in options.items()]], env=env, check=True)


if __name__ == "__main__":
    main()
