# 正确性报告 · 子题 3 `Qwen3.8-27B`

> 口径：本报告只含 **CPU 主机可复现** 的正确性验证；GPU/NPU 项一律标 `NOTE(verify-on-gpu)` / "待实测"，未虚构任何数字。
> 生成：2026-12-26 ｜ 上游基线 `InfiniOps` master `b4ad71b`

## 0. 模型事实（config.json 实读，2026-12-26）

- `model_type=qwen3_5`（InfiniLM 已注册）；64 层 / hidden 5120；GDN 线性注意力×3 + 全注意力×1；head_dim 256；MTP 1；视觉塔 1152/27/16/16。

## 1. 验证对象（本 PR 新增算子，均纯新增、默认零影响）

| 算子 | 文件 | 契约 |
|---|---|---|
| `silu`（slot-9） | `src/ninetoothed/ops/silu/{build.py,silu.h}` | `src/base/silu.h`：同 shape / 同 dtype / rank 2–4 |
| `silu_and_mul`（slot-9，融合） | `src/ninetoothed/ops/silu_and_mul/{build.py,silu_and_mul.h}` | `src/base/silu_and_mul.h`：`input[..., 2H] → out[..., H]`，`out = silu(gate) * up` |

## 2. 已完成的 CPU 侧验证（可复现）

| 项 | 命令 | 结果 |
|---|---|---|
| 语法检查 | `python3 -m py_compile src/ninetoothed/ops/silu{, _and_mul}/build.py` | ✅ 通过 |
| `silu` premake 配置接受性（桩） | 桩 ninetoothed 记录调用 + 真 ntops `silu.premake` | ✅ 9/9 配置（ndim 2–4 × fp32/fp16/bf16） |
| `silu` N0 对拍 | `python3 docs/competition/silu_n0_parity.py` | ✅ **81/81**（P2 扩：新增 (1,1)/(3,7)/(17,33)/(1,1024)/(129,1152) 极小/奇数/非对齐形状） |
| `silu_and_mul` SSA 降级（真实 ninetoothed compiler） | `ninetoothed.compiler.driver.lower(..., backend="triton", caller="cuda")` on CPU | ✅ **9/9 配置**降级成功 |
| `silu_and_mul` N0 对拍 | `python3 docs/competition/silu_and_mul_n0_parity.py` | ✅ **99/99**（含 18 项融合-非融合不变式；P2 同扩极小/奇数/非对齐形状） |
| 降级产物留档 | `docs/competition/evidence/silu_and_mul_2d_bf16.triton.py.txt` | 含 gate/up 独立 `tl.load` + 尾块 mask |

**N0 判据**（两个脚本一致）：`|ker − ref| ≤ rel·|ref| + abs_floor`，其中
rel = fp32 1e-5 / fp16 5e-3 / bf16 1.5e-2，abs_floor = 32× 对应 dtype 最小正规数；
x ∈ [−10, 10]；覆盖 rank 2/3/4、非对齐尾块（1024/1025）、三 dtype。

**`silu_and_mul` 的 wrapper 切片口径**：`[..., 2H]` 输入被切成 gate（前 H 列）与 up（后 H 列）
两个指针偏移视图（`offset = hidden_size * element_size`，与 `fused_qk_rms_norm` 同法）；
N0 脚本按同一口径模拟（`gate = x[..., :H]`、`up = x[..., H:]`）。

## 3. 待 GPU（`NOTE(verify-on-gpu)`，算力到位后补）

| 项 | 状态 |
|---|---|
| `silu` / `silu_and_mul` kernel 编译 + 执行 | ⏳ 未验证 |
| kernel 数值对拍（真机 vs N0 参考） | ⏳ 未验证 |
| C++ dispatcher 真实签名核对（silu_and_mul 三张量 ABI） | ⏳ 未验证（降级已给出 `gate/up/output` 三公开张量） |
| 端到端正确性（官方口径：MMLU 总准确率，绝对差 ≤ 1 个百分点） | ⏳ 未验证 |
| TTFT / TPOT / 吞吐 / 显存 | ⏳ 未实测 |

## 4. 单位置声明
本报告不包含任何"实测"性能数字；所有 GPU/NPU 结论保持 `NOTE(verify-on-gpu)`。

## 5. 补记（P1 级证据，2026-12-26 第 7 轮）
- `silu_and_mul` 的 C++ dispatcher 签名已本地生成并核对：`supports_cpp_export=True`，
  9 变体导出成功，签名为 `(stream, tensor_0..2, config_0, config_1)`，与 wrapper 的
  6 参数 launch 调用逐参一致（证据：`docs/competition/evidence/infini_ops_ninetoothed_silu_and_mul.h.txt`）。
