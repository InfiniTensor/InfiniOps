#!/usr/bin/env bash
# Compile against the installed SDK, the same RT and the pinned torch wheel.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
"${CXX:-c++}" -std=c++20 -DNDEBUG -O2 -DINFINIOPS_REQUIRE_ABI_CONFIG=1 \
  -I"${SDK:?}/include" -I"${RT:?}/include" -I"${CUDA_HOME:?}/include" -I"${T:?}/include" \
  "$here/main.cc" -L"$SDK/lib" -L"$RT/lib" -L"$CUDA_HOME/lib64" -L"$T/lib" \
  -linfiniops -linfinirt -lcudart -lcuda -lc10_cuda -lc10 -pthread -o check_flash_attention
