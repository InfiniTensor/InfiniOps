# silu_and_mul 验证证据（CPU-only，2026-12-26）

- `silu_and_mul_2d_bf16.triton.py.txt`：2D bf16 配置的 SSA 降级产物（真实 `ninetoothed`
  编译器 `driver.lower`，backend `triton`，caller `cuda`）。全部 9 个配置
  （ndim 2-4 × fp32/fp16/bf16）在纯 CPU 主机降级成功。
- `infini_ops_ninetoothed_silu_and_mul.h.txt`：C++ dispatcher 签名（`write_dispatcher` 输出）：
  `launch_infini_ops_ninetoothed_silu_and_mul(stream, tensor_0, tensor_1, tensor_2, config_0, config_1)`
  —— 3 张量（gate / up / output）+ 2 int 配置（ndim / dtype），与 wrapper
  `src/ninetoothed/ops/silu_and_mul/silu_and_mul.h` 的 launch 调用逐参一致（6 参数）。
- `docs/competition/silu_and_mul_n0_parity.py`：N0 对拍（99/99 PASS，含 18 项融合-非融合
  不变式），镜像 C++ wrapper 的 gate/up 指针偏移切片口径。
- kernel 编译 / 执行 / 计时：**NOTE(verify-on-gpu)**（本机无 CUDA 设备）。
