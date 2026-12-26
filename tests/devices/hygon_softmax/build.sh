#!/usr/bin/env bash
# From a separate build directory:
# SDK=/path/to/sdk-ops RT=/path/to/rt HYGON_FIXED_OPS=/path/to/inputs bash /path/to/this/build.sh
# With the intended device mapped to ordinal 0, run ./hygon_softmax.
set -euo pipefail
src=$(cd "$(dirname "$0")/../../.." && pwd)
dtk="$src/providers/hygon/dtk"
cuda=${HYGON_DTK_CUDA_ROOT:-/opt/dtk/cuda/cuda}
inputs="${HYGON_FIXED_OPS:?}/src"
(cd "$inputs" && awk '{print $1 "  " $2}' "$dtk/softmax/native-source.sha256" | sha256sum -c -)
flags=(-std=c++17 -O3 -D_GLIBCXX_USE_CXX11_ABI=1 -DINFINIOPS_REQUIRE_ABI_CONFIG=1 -DWITH_HYGON=1
       -I"$cuda/include" -I"${SDK:?}/include" -I"${RT:?}/include" -I"$inputs")
for source in "$dtk/softmax/softmax.cc" "$dtk/softmax_backward/softmax_backward.cc" \
              "$src/tests/devices/hygon_softmax/main.cc"; do
  "$cuda/bin/nvcc" "${flags[@]}" -x cu -arch=gfx936 -c "$source" -o "$(basename "$source").o"
done
"$cuda/bin/nvcc" -arch=gfx936 -Wl,--wrap=hipStreamGetDevice main.cc.o softmax.cc.o softmax_backward.cc.o \
  -L"$SDK/lib" -L"$RT/lib" -L"$cuda/lib64" -linfiniops -linfinirt -lcudart -L"$cuda/../../lib" -lamdhip64 -o hygon_softmax
