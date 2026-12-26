#!/usr/bin/env bash
# Point SDK to the optional ascend/ascendc/multi_tensor_adamw_cast installation.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
g++ -std=c++17 -O2 -ffp-contract=off -DINFINIOPS_REQUIRE_ABI_CONFIG=1 \
  -I"${SDK:?}/include" -I"${RT:?}/include" -I"${ASCEND_HOME_PATH:?}/include" \
  "$here/main.cc" -L"$SDK/lib" -L"$RT/lib" -L"$ASCEND_HOME_PATH/lib64" \
  -linfiniops -linfinirt -lascendcl -lnnopbase -lopapi -o ascend_adamw_cast
