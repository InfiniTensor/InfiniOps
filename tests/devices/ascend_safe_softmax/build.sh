#!/usr/bin/env bash
# Install the optional AscendC safe_softmax provider, ACLNN softmax, copy,
# max_dim, predicates, masked_fill_scalar and the clamp_scalar/is_inf leaves.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
g++ -std=c++17 -O2 -ffp-contract=off -DINFINIOPS_REQUIRE_ABI_CONFIG=1 \
  -I"${SDK:?}/include" -I"${RT:?}/include" -I"${ASCEND_HOME_PATH:?}/include" \
  "$here/main.cc" -L"$SDK/lib" -L"$RT/lib" -L"$ASCEND_HOME_PATH/lib64" \
  -linfiniops -linfinirt -lascendcl -o ascend_safe_softmax
