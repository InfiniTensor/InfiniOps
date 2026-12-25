#!/usr/bin/env bash
set -eu
src="$(cd "$(dirname "$0")" && pwd)"
dtk=${DTK_ROOT:-/opt/dtk}
torch=$(python3 -c 'import torch,os;print(os.path.dirname(torch.__file__))')
abi=$(python3 -c 'import torch;print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
g++ -O2 -std=c++17 -fPIC -shared -D__HIP_PLATFORM_AMD__ -DUSE_ROCM -D_GLIBCXX_USE_CXX11_ABI="$abi" \
 -I"$src/../../include" -I"$torch/include" -I"$dtk/include" \
 "$src/provider.cpp" -L"$torch/lib" -L"$dtk/lib" \
 -ltorch -ltorch_cpu -ltorch_hip -lc10 -lc10_hip -lamdhip64 -o libinfiniops_hcu_sampling.so
