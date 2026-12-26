#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
"${CXX:-c++}" -std=c++17 -O2 -DINFINIOPS_REQUIRE_ABI_CONFIG=1 \
  -I"${SDK:?}/include" -I"${RT:?}/include" -I"${CUDA_HOME:?}/include" \
  "$here/main.cc" -L"$SDK/lib" -L"$RT/lib" -L"$CUDA_HOME/lib64" \
  -linfiniops -linfinirt -lcudart -lcuda -o check_gelu_backward "$@"
