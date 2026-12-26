#!/usr/bin/env bash
# Optional standalone experiment. Requires a DTK Ops SDK with safe_softmax, softmax,
# max_dim, activation_ops and masked_fill_scalar, plus its matching RT.
# Build outside the source tree with SDK=... RT=... bash /path/to/build.sh
# Run with one visible device: ./hygon_safe_softmax EXPECTED_PCI_BUS_ID
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cuda=${HYGON_DTK_CUDA_ROOT:-/opt/dtk/cuda/cuda}
"$cuda/bin/nvcc" -x cu -arch=gfx936 -O3 -std=c++17 \
  -D_GLIBCXX_USE_CXX11_ABI=1 -DINFINIOPS_REQUIRE_ABI_CONFIG=1 \
  -I"$cuda/include" -I"${SDK:?}/include" -I"${RT:?}/include" \
  "$here/main.cu" -L"$SDK/lib" -L"$RT/lib" -L"$cuda/lib64" \
  -linfiniops -linfinirt -lcudart -ldl -Wl,--export-dynamic -o hygon_safe_softmax
