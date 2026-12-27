# 正确性报告 · 子题 2 `MiniCPM-V-2_6`（视觉塔 K1/K2/K3）

> 口径：本报告只含 **CPU 主机可复现** 的正确性验证；GPU/NPU 项一律标 `NOTE(verify-on-gpu)` / "待实测"，未虚构任何数字。
> 生成：2026-12-26 ｜ 上游基线 `InfiniOps` master `b4ad71b`

## 1. 验证对象（本 PR 新增算子，均纯新增、默认零影响）

| 算子 | 文件 | 说明 |
|---|---|---|
| `layer_norm`（K1，slot-9） | `src/ninetoothed/ops/layer_norm/{build.py,layer_norm.h}` | ntops premake 适配（运行期 int64 宽度 + wrapper 绑定单尾维） |
| `gelu`（K2，slot-9） | `src/ninetoothed/ops/gelu/{build.py,gelu.h}` | erf / tanh 双变体拆两个 AOT kernel |
| `fused_add_layer_norm`（K3，slot-9） | `src/base/fused_add_layer_norm.h` + `src/ninetoothed/ops/fused_add_layer_norm/{build.py,fused_add_layer_norm.h}` | 自研基类 + premake + wrapper；residual_out 逐位一致不变式 |

## 2. 已完成的 CPU 侧验证（可复现）

| 项 | 命令 | 结果 |
|---|---|---|
| N0 自建参考对拍 | `python3 docs/competition/n0_parity.py --selftest` | ✅ **438/438** |
| N0 覆盖 | 见 `docs/competition/README.md` | dtype 误差界、边界用例、融合不变式、退化形状、residual_out 逐位断言、非对齐尾块 N∈{1024,1025} |
| `py_compile` 三个 build.py | `python3 -m py_compile src/ninetoothed/ops/{layer_norm,gelu,fused_add_layer_norm}/build.py` | ✅ 通过 |
| SSA 降级（前端 lowering） | 真实 ninetoothed 编译器产出 triton 源码 | ✅ 三算子全过（产物：`docs/competition/evidence/*_0.triton.py.txt` ×3） |
| C++ dispatcher 真实签名（K1 6 张量 / K3 7 张量） | 本地桩闭环，与 wrapper launch 调用逐参一致 | ✅（证据：`docs/competition/evidence/*_dispatcher_real_signature.h.txt` ×2） |

**N0 判据**：`n0_reference.py` 为 float64 参考；per-dtype 相对误差界 fp32 1e-5 / bf16 1e-2 / fp16 1e-3；
融合不变式 `fused_add_layer_norm(x, r) == layer_norm(x + r)`（单遍 vs 两遍数值路径不同 → 非平凡）；
`residual_out == cast(fp32(x)+fp32(r), dtype)` 逐位一致。

## 3. 待 GPU（`NOTE(verify-on-gpu)`，算力到位后补）

| 项 | 状态 |
|---|---|
| K1/K2/K3 kernel 编译 + 执行 | ⏳ 未验证 |
| kernel 数值对拍（真机 vs N0 参考） | ⏳ 未验证 |
| K2 gelu dispatcher 签名复验 | ⏳ 未验证（桩环境假错残留项） |
| 端到端正确性（官方口径：MMLU 总准确率，绝对差 ≤ 1 个百分点） | ⏳ 未验证 |
| TTFT / TPOT / 吞吐 / 显存 | ⏳ 未实测 |

## 4. 单位置声明
本报告不包含任何"实测"性能数字；所有 GPU/NPU 结论保持 `NOTE(verify-on-gpu)`。

## 6. 补记（P0 修复，2026-12-27 第 14 轮）
- 问题：`fused_add_layer_norm` 的 premake 原在**第一个循环里**写 `residual[i] = rounded_sum`，后续方差/输出循环又读 `residual[i]`；九齿 lower 会把该写复制进多个循环 → 读后写自身（重复相加）。静态产物里 `tl.store(residual, ...)` 出现 **3 次**（`docs/competition/evidence/infini_ops_ninetoothed_fused_add_layer_norm_0.triton.py.txt` 旧版）。
- 修法：前三遍都**本地重算** `rounded = cast(fp32(input)+fp32(residual))`（数值完全等价），只在最后一个循环写一次 residual。
- 复核（CPU 可复现）：重新 lower **9/9 配置**，`tl.store(residual)` 与 `tl.store(input)` 各 **1 次**；产物已更新进 evidence。
- 仍未验证：真机数值对拍（`NOTE(verify-on-gpu)`）——本条修复消除了"读后写自身"的语义风险，但 kernel 本身仍未在 GPU 上跑过。
