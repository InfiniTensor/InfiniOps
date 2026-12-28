#!/usr/bin/env bash
set -eu
src="$(cd "$(dirname "$0")" && pwd)"
dtk=${DTK_ROOT:-/opt/dtk}
site=$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["platlib"])')
torch="$site/torch"
wheels=${INFINI_HCU_MHC_WHEELS:-$site}
g++ -O2 -std=c++17 -fPIC -shared -D__HIP_PLATFORM_AMD__ -DUSE_ROCM \
 -I"$src/../../include" -I"$torch/include" -I"$torch/include/torch/csrc/api/include" -I"$dtk/include" \
 "$src/provider.cpp" -L"$torch/lib" -L"$dtk/lib" \
 -ltorch -ltorch_cpu -ltorch_hip -lc10 -lc10_hip -lamdhip64 \
 "$wheels"/lightop/op.*.so "$wheels"/deepgemm/op.*.so -o libinfiniops_hcu_mhc.so
