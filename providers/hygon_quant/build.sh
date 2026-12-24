#!/usr/bin/env bash
set -eu
src="$(cd "$(dirname "$0")" && pwd)"
dtk=${DTK_ROOT:-/opt/dtk}
site=$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["platlib"])')
torch="$site/torch"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"$dtk/bin/hipcc" -O3 -fPIC -std=c++17 --offload-arch="${GPU_ARCH:-native}" -c "$src/kernels.cu" -o "$tmp/kernels.o"
g++ -O2 -std=c++17 -fPIC -shared -D__HIP_PLATFORM_AMD__ -DUSE_ROCM -DWITH_HYGON=1 \
 -I"$src/../../include" -I"$torch/include" -I"$torch/include/torch/csrc/api/include" -I"$dtk/include" \
 "$src/provider.cpp" "$tmp/kernels.o" -L"$torch/lib" -L"$dtk/lib" \
 -ltorch -ltorch_cpu -ltorch_hip -lc10 -lc10_hip -lamdhip64 -lrocblas \
 "$site"/deepgemm/op.*.so "$site"/lightop/op.*.so -o libinfiniops_hcu_quant.so
