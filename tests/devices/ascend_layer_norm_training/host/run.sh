#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../../.."
rt=$(cd "${1:?InfiniRT source directory}" && pwd)
out=${2:?fresh output directory}
testdir=tests/devices/ascend_layer_norm_training
leaves=providers/ascend/ascendc/ops/normalization
mkdir -p "$out/include/infini/ops/contracts"
python3 -B "$rt/scripts/generate_public_headers.py" --devices cpu --runtime-header "$rt/src/runtime.h" \
  --output-dir "$out/include" --source-output "$out/dispatch.cc"
python3 -B tools/generate_contracts.py --contract contracts/normalization/layer_norm_{training,backward}.json \
  --output "$out/include/infini/ops/contracts" --catalog-source "$out/catalog.cc" \
  --index "$out/index.json" --public-paths normalization/layer_norm_{training,backward} --include-root include
assembly=()
for op in training backward; do
  file="$leaves/layer_norm_$op/rows.cc"
  assembly+=(--leaf-anchor "$file" "leaf_$op" --implementation "$file" "normalization/layer_norm_$op" ascend)
done
python3 -B tools/assemble_providers.py --output "$out/assembly.cc" --index "$out/index.json" \
  "${assembly[@]}" "$leaves"/layer_norm_{training,backward}/rows.cc
# Compile the actual kernels against the host instruction model, then the actual
# host leaves against generated stand-ins for the three CANN launch headers.
cat >"$out/kernels.h" <<'CPP'
#pragma once
#include <acl/acl.h>
#include "vector.h"
#define INFINIOPS_ASCEND_KERNEL
#undef INFINIOPS_IMPLEMENTATION
#define INFINIOPS_IMPLEMENTATION(role, impl)
#include "layer_norm_training/rows.cc"
#include "layer_norm_backward/rows.cc"
#undef INFINIOPS_ASCEND_KERNEL
#undef INFINIOPS_IMPLEMENTATION
#define INFINIOPS_IMPLEMENTATION(role, impl) INFINIOPS_DETAIL_##role(impl)
CPP
for kernel in infini_ln_training_rows infini_ln_backward_rows infini_ln_backward_finish; do
  cat >"$out/aclrtlaunch_$kernel.h" <<CPP
#include "kernels.h"
template<class... A> int aclrtlaunch_$kernel(int count, void *stream, A... args) {
  if (!stream || count <= 0) return 1;
  ++mock_acl::launches;
  mock_acl::elapsed += 0.125f;
  AscendC::blocks = count;
  for (AscendC::idx = 0; AscendC::idx < count; ++AscendC::idx) $kernel(args...);
  return 0;
}
CPP
done
flags=(-std=c++17 -O1 -g -ffp-contract=off -fsanitize="${SANITIZERS:-undefined,bounds}" -fno-sanitize-recover=all -DLN_HOST
  -I"$out" -I"$out/include" -I"$rt/include" -Iinclude -I"$rt/src" -I"$leaves" -I"$testdir/host")
for op in training backward; do
  "${CXX:-c++}" "${flags[@]}" -DINFINIOPS_LEAF_ANCHOR="leaf_$op" \
    "-DINFINIOPS_LEAF_ID=\"ascend_vector.ascend.normalization.layer_norm_$op.rows\"" \
    -c "$leaves/layer_norm_$op/rows.cc" -o "$out/$op.o"
done
"${CXX:-c++}" "${flags[@]}" "$testdir/main.cc" "$testdir/host/runtime.cc" src/runtime.cc "$out/assembly.cc" "$rt/src/tensor_view.cc" "$out"/{training,backward}.o -o "$out/check"
"$out/check" 0
INFINIOPS_ONLINE=1 "$out/check" online
INFINIOPS_ONLINE=1 "$out/check" reverse
INFINIOPS_ONLINE=0 "$out/check" disabled
