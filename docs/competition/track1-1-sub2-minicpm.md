# 赛道 1 · 赛题 1-1 子题 2 · `MiniCPM-V-2_6` 九齿优化方案（PR 稿）

> 提交人：yanggg1133 ｜ 2026-12-26 ｜ 上游基线 `InfiniOps` master `b4ad71b`
> 模型：https://huggingface.co/openbmb/MiniCPM-V-2_6
> 状态：**提交态 PR**——算子层交付物已就绪，GPU 端编译/运行/计时 0 次（全部 `NOTE(verify-on-gpu)` / "待实测"，不虚构数字）。

## 1. 模型事实与可行性

- `MiniCPM-V-2_6` 的视觉编码器是 **SigLIP 家族**（`vision_config.hidden_size=1152`、depth 27、heads 16、patch 16）——`InfiniLM` main 已有 `csrc/models/minicpmv/`、`minicpm4/` 与 `minicpm_sala_allocate_kv_cache_tensors`（源码实证）→ 基线可直接跑。
- 视觉塔结构：patch-embed conv → 每 block `LayerNorm → Attention → LayerNorm → MLP(GELU-tanh)` → 末层 LN。
- **昇腾平台缺口（差异化根基，源码实证）**：`src/native/ascend/ops/` 缺 `conv2d` / `layer_norm` / `gelu` 三类 → 视觉塔在昇腾上不是"慢"而是"跑不起来"。

## 2. 热点排序（静态推断，**未 profile**，算力到位后重排定稿）

| 序 | 热点 | 九齿 provider 现状 | 本 PR / 后续 |
|---|---|---|---|
| 1 | `layer_norm`（每 block 2 次 + 末层 1 次，**最多**） | 缺（ntops 有 premake） | **K1**（本 PR 交付） |
| 2 | `fused_add_layer_norm`（pre-LN + residual） | 缺（上游仅 FusedAddRmsNorm，无 LN 版） | **K3**（本 PR 自研） |
| 3 | `gelu_tanh`（MLP 内，与 HF `gelu_pytorch_tanh` 对齐） | 缺（ntops 有 erf/tanh） | **K2**（本 PR 交付） |
| 4 | `patch_embed` 的 im2col+GEMM | 对手已占（determine123 #1064 6D Pack + Batched Conv2d GEMM，CUDA-only） | **降级为 K4 备选**，不撞车 |

**主攻 K1 → K3 → K2**：三者都在层内高频，与对手的 patch_embed 点位不重叠。

## 3. 本 PR 改动（纯新增文件，默认零影响）

| 算子 | 文件 | 说明 |
|---|---|---|
| K1 `layer_norm` | `src/ninetoothed/ops/layer_norm/{build.py,layer_norm.h}` | ntops premake 两处必要适配（运行期 int64 宽度 + wrapper 绑定单尾维）→ 对任意归一化宽度通用（含 1152 非 2 幂尾 tile 掩码） |
| K2 `gelu` | `src/ninetoothed/ops/gelu/{build.py,gelu.h}` | erf / tanh 双变体拆两个 AOT kernel |
| K3 `fused_add_layer_norm` | `src/base/fused_add_layer_norm.h` + `src/ninetoothed/ops/fused_add_layer_norm/{build.py,fused_add_layer_norm.h}` | 自研基类 + premake + wrapper；fp32 求和→rounded 回写 residual_out（逐位一致不变式）→两遍式掩码 mean/var→affine；`has_bias` 可选 |

配套：`docs/competition/{n0_parity.py,n0_reference.py,README.md,accuracy_report.md,SUBMISSION.md}`、`docs/competition/evidence/`（SSA 降级 ×3 + dispatcher 签名 ×2）、仓库根 `HONOR_CODE.md`/`REFERENCE.md`/`NOTICE.md`。

## 4. 验证状态（诚实口径）

| 项 | 状态 | 说明 |
|---|---|---|
| N0 自建参考对拍 | ✅ **438/438** | `python3 docs/competition/n0_parity.py --selftest`（含 residual_out 逐位断言、融合不变式、非对齐尾块） |
| `py_compile` | ✅ | 三 build.py 通过 |
| SSA 降级（前端 lowering） | ✅ | 三算子全过（`evidence/*_0.triton.py.txt` ×3） |
| C++ dispatcher 真实签名 | ✅ | K1 6 张量 + K3 7 张量，与 wrapper launch 调用逐参一致（`evidence/*_dispatcher_real_signature.h.txt` ×2） |
| **GPU/NPU** | ⏳ | kernel 编译/执行、数值对拍、端到端计时 —— `NOTE(verify-on-gpu)` / 待算力 |

## 5. 差异点（一句话）

对手在 **CUDA-only 的 patch_embed conv2d**；我方在 **norm/激活链（layer_norm/gelu/fused_add_layer_norm）的跨平台 NineToothed provider**，与对手点位不重叠，且补齐昇腾侧"跑不起来"的三类算子。

## 6. 计划

算力到位：K2 gelu dispatcher 签名真机复核 → kernel 数值对拍 → M6 计时（TTFT/吞吐前后对比表，注明 batch/warm-up/迭代数）→ 更新本 PR。
