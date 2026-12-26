#!/usr/bin/env bash
# Source CANN 9.1 first. Build does not initialize or select an NPU.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=$(cd "$here/../../.." && pwd)
action=${1:?build or run}
out=${2:?absolute build directory}
[[ $out == /* ]] || { echo 'absolute directory required' >&2; exit 2; }
: "${ASCEND_HOME_PATH:?source CANN 9.1 set_env.sh}"
: "${RT_PREFIX:?matching installed Ascend InfiniRT prefix}"
export CMAKE_BUILD_PARALLEL_LEVEL=2 MAKEFLAGS=-j2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="$out/sdk/lib:$out/sdk/lib64:$RT_PREFIX/lib:$RT_PREFIX/lib64:$ASCEND_HOME_PATH/lib64:${LD_LIBRARY_PATH:-}"
case "$action" in
  build)
    : "${PINNED_OPS:?absolute path to original InfiniOps 1ca4777}"
    [[ ! -e $out ]] || { echo 'use a fresh path' >&2; exit 2; }
    mkdir -p "$out"
    exec > >(tee "$out/build.log") 2>&1
    pin=()
    if [[ -n ${RT_REVISION:-} ]]; then
      digest=$(sha256sum "$RT_PREFIX/lib/libinfinirt.so" | cut -d' ' -f1)
      pin+=("-DINFINIOPS_PINNED_RT_REVISION=$RT_REVISION" "-DINFINIOPS_PINNED_RT_SHA256=$digest")
    fi
    cmake -S "$src" -B "$out/ops" -DCMAKE_BUILD_TYPE=Release \
      "${pin[@]}" -DCMAKE_INSTALL_LIBDIR=lib -DCMAKE_PREFIX_PATH="$RT_PREFIX" -DCMAKE_INSTALL_PREFIX="$out/sdk" \
      -DBUILD_TESTING=OFF -DINFINIOPS_ENABLE_BUILTIN_CPU=OFF \
      -DINFINIOPS_ENABLE_LEGACY=OFF -DINFINIOPS_ENABLE_PORTABLE=OFF \
      '-DINFINIOPS_PLATFORM_PACKAGES=ascend/aclnn/layer_norm_training;ascend/ascendc/ops' \
      '-DINFINIOPS_FILES_ascend_vector=normalization/layer_norm_training/rows.cc;normalization/layer_norm_backward/rows.cc' \
      -DINFINIOPS_ASCENDC_CANN="$ASCEND_HOME_PATH" \
      -DINFINIOPS_ASCEND_LAYERNORM_CANN="$ASCEND_HOME_PATH" \
      -DINFINIOPS_ASCEND_LAYERNORM_PINNED_OPS="$PINNED_OPS"
    cmake --build "$out/ops" --parallel 2
    cmake --install "$out/ops"
    cmake -S "$here" -B "$out/test" -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_PREFIX_PATH="$out/sdk;$RT_PREFIX"
    cmake --build "$out/test" --parallel 2
    ;;
  run)
    ordinal=${3:?idle device ordinal required}
    [[ $ordinal =~ ^[0-9]+$ ]] || exit 2
    log=$(mktemp "$out/device-$ordinal.XXXXXX")
    echo "raw results: $log"
    "$out/test/ascend_layer_norm" "$ordinal" 2>&1 | tee "$log"
    ;;
  *) exit 2 ;;
esac
