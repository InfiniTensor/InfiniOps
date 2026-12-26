#!/usr/bin/env bash
# CANN 9.1, matching Ascend InfiniRT and fixed ACLNN helper inputs.
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd)
dir=${1:?pass an absolute build directory}
[[ $dir == /* ]]
export CMAKE_BUILD_PARALLEL_LEVEL=2
cann=${ASCEND_TOOLKIT_LINK:-$ASCEND_HOME_PATH}
fixed=$INFINI_ASCEND_INPUTS/fixed-1ca4777
cmake -S "$root" -B "$dir/ops" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$dir/sdk" -DCMAKE_INSTALL_LIBDIR=lib \
  -DCMAKE_PREFIX_PATH="$INFINI_RT_ROOT" -DBUILD_TESTING=OFF \
  -DINFINIOPS_ENABLE_BUILTIN_CPU=OFF -DINFINIOPS_ENABLE_LEGACY=OFF \
  -DINFINIOPS_ENABLE_PORTABLE=OFF -DINFINIOPS_INSTALL_TESTING=ON \
  '-DINFINIOPS_PLATFORM_PACKAGES=ascend/aclnn/pointwise;ascend/aclnn/copy;ascend/ascendc/ops' \
  -DINFINIOPS_FILES_ascend_vector=arithmetic/mul/tiled.cc \
  -DINFINIOPS_ASCEND_POINTWISE_PINNED_OPS="$fixed" -DINFINIOPS_ASCEND_POINTWISE_CANN="$cann" \
  -DINFINIOPS_ASCEND_COPY_PINNED_OPS="$fixed" -DINFINIOPS_ASCEND_COPY_CANN="$cann" \
  -DINFINIOPS_ASCENDC_CANN="$ASCEND_HOME_PATH"
cmake --build "$dir/ops" --parallel 2
cmake --install "$dir/ops"
cmake -S "$root/tests/devices/ascend_mul" -B "$dir/check" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$dir/sdk;$INFINI_RT_ROOT"
cmake --build "$dir/check" --parallel 2
