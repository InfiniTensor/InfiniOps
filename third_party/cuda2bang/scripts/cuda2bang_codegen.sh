#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  cuda2bang_codegen.sh INPUT.cu OUTPUT.mlu [cgeist options...]
  cuda2bang_codegen.sh --compiler-help
  cuda2bang_codegen.sh --compiler-version
  cuda2bang_codegen.sh --help
EOF
}

die() {
    printf 'cuda2bang: %s\n' "$*" >&2
    exit 1
}

case "${1:-}" in
    -h|--help)
        usage
        exit 0
        ;;
    --compiler-help|--compiler-version)
        [[ $# -eq 1 ]] || die "Provide no arguments after \`$1\`."
        ;;
    *)
        if (( $# < 2 )); then
            usage >&2
            exit 2
        fi
        ;;
esac

[[ $(uname -s) == Linux && $(uname -m) == aarch64 ]] ||
    die 'The packaged cgeist requires Linux AArch64.'

tool_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
runtime=${CUDA2BANG_HOME:-$tool_dir}
runtime=$(cd -- "$runtime" && pwd -P) || die 'The CUDA2BANG runtime directory is missing.'
cgeist=$runtime/bin/cgeist
resource_dir=$runtime/clang-resource

[[ -x $cgeist && -f $runtime/lib/libLLVMSupport.so.18git &&
   -f $resource_dir/include/__clang_cuda_runtime_wrapper.h ]] ||
    die 'Install the complete CUDA2BANG runtime package as described in README.md.'

case "$1" in
    --compiler-help)
        exec "$cgeist" --help
        ;;
    --compiler-version)
        exec "$cgeist" --version
        ;;
esac

input=$1
output=$2
shift 2
[[ $input == /* ]] || input=$PWD/$input
[[ $output == /* ]] || output=$PWD/$output
[[ -f $input && -r $input ]] || die "Cannot read input \`$input\`."
[[ ! -d $output && ! $input -ef $output ]] || die "Invalid output path \`$output\`."

cuda_home=${CUDA_HOME:-/usr/local/cuda}
[[ -f $cuda_home/include/cuda.h ]] || die 'Set `CUDA_HOME` to a CUDA Toolkit directory with `include/cuda.h`.'

export POLYGEIST_VECTORIZE_SIZE=${POLYGEIST_VECTORIZE_SIZE:-1}
export POLYGEIST_GPU_KERNEL_BLOCK_SIZE=${POLYGEIST_GPU_KERNEL_BLOCK_SIZE:-128}
export POLYGEIST_GPU_KERNEL_COARSEN_THREADS=1
export POLYGEIST_GPU_KERNEL_COARSEN_BLOCKS=1

temporary_output=$(mktemp --suffix=.mlu -- "${output%/*}/.cuda2bang.XXXXXXXX")
trap 'rm -f -- "$temporary_output"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

"$cgeist" --function='*' -cuda-lower -output-intermediate-gpu -scal-rep=0 \
    -raise-scf-to-affine -nocudalib --cuda-path="$cuda_home" \
    --cuda-gpu-arch="${CUDA2BANG_CUDA_ARCH:-sm_70}" -parallel-licm=1 \
    -gpu-kernel-structure-mode=block_thread_noops --enable-buffer-elim=0 -O2 \
    -resource-dir="$resource_dir" -use-original-gpu-block-size \
    --emit-npu=distribute.mincut -use-my-pass -bang-dump-file="$temporary_output" \
    -o /dev/null "$@" "$input"

[[ -s $temporary_output ]] || die 'The compiler did not write BANG C output.'
mv -fT -- "$temporary_output" "$output"
