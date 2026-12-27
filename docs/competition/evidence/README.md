# fused_add_layer_norm 证据（CPU-only）

- `infini_ops_ninetoothed_fused_add_layer_norm_0.triton.py.txt`：2D fp32 配置的 SSA 降级产物（**2026-12-27 修复后重导**：`residual` 仅 1 次 store，修复前为 3 次）。
- `*_dispatcher_real_signature.h.txt`：C++ dispatcher 真实签名。
- kernel 编译/执行/计时：**NOTE(verify-on-gpu)**。
