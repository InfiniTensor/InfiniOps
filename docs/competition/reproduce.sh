#!/usr/bin/env bash
# 一键复现（子题2 · MiniCPM-V-2_6）—— 只覆盖 CPU 可复现部分。
# GPU/NPU 步骤（kernel 编译/执行/数值对拍/计时）见 accuracy_report.md §3，全部标 NOTE(verify-on-gpu)。
# 用法： bash docs/competition/reproduce.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

echo "== [1/3] py_compile =="
python3 -m py_compile \
  src/ninetoothed/ops/layer_norm/build.py \
  src/ninetoothed/ops/gelu/build.py \
  src/ninetoothed/ops/fused_add_layer_norm/build.py

echo "== [2/3] N0 parity (期望 438/438) =="
python3 docs/competition/n0_parity.py --selftest

echo "== [3/3] SSA lowering (可选：需 ninetoothed(+ntops/torch) 在 PYTHONPATH 上) =="
python3 - <<'EOF_LOWER' || true
try:
    import importlib.util
    import pathlib

    from ninetoothed.compiler.driver import lower
except Exception as exc:  # 依赖缺失就跳过，不影响前两步
    print(f"  (skipped: {type(exc).__name__}: {exc})")
    raise SystemExit(0)

for name in ("layer_norm", "gelu", "fused_add_layer_norm"):
    p = pathlib.Path(f"src/ninetoothed/ops/{name}/build.py")
    spec = importlib.util.spec_from_file_location(f"{name}_build", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    n = 0
    for cfg in m._CONFIGS:
        arr, app, tensors = m.premake(**cfg[1])
        lower(arr, app, tensors, backend="triton", caller="cuda",
              kernel_name=f"infini_ops_ninetoothed_{name}")
        n += 1
    print(f"  {name}: {n}/{len(m._CONFIGS)} configs lowered")
EOF_LOWER

echo "== 完成。GPU 步骤见 docs/competition/accuracy_report.md §3（NOTE(verify-on-gpu)）=="
