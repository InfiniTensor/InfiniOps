# 赛道 1 · 赛题 1-1 子题 3 · `Qwen3.8-27B` 九齿优化方案（PR 稿）

> 提交人：yanggg1133 ｜ 2026-12-25 ｜ 上游基线 `InfiniOps` master `b4ad71b`
> 模型：https://huggingface.co/Qwen/Qwen3.8-27B
> 状态：**提交态 PR**——算子层交付物已就绪，GPU 端编译/运行/计时 0 次（全部 `NOTE(verify-on-gpu)` / "待实测"，不虚构数字）。

## 1. 模型事实与可行性

- `Qwen3.8-27B` 为 **dense 27B** 文本模型（**待核**：层数/hidden/注意力配置以官方 config.json 为准；SwiGLU MLP 与 per-layer qk_norm 为 Qwen3 系既知结构，**待核**）。
- **P0 风险项（基线期首先确认）**：InfiniLM 当前 `csrc/models/` 目录清单（`qwen2 / qwen3 / qwen3_5 / qwen3_5_moe / qwen3_moe / qwen3_next / qwen3_vl / ...`，main 实证）**无 `qwen3.8` / `qwen3_8` 目录**。子题 3 的官方 config `model_type` 若落在既有实现（如与 `qwen3_5` dense 同构）→ 基线直接可跑；若为新 model_type → 需先做模型注册/适配（InfiniLM MODELS.md 给出注册宏与目录规范，工作量可控），再进入九齿优化。**此项在基线期 2 小时内定案**，本 PR 不预支该工作量。
- 推理路径热点与子题 1 同源（SwiGLU + qk_norm + GEMM），但 dense 27B 无 MoE/DeltaNet 分支，热点更集中。

## 2. 热点排序（静态推断，**未 profile**，算力到位后重排定稿）

| 序 | 热点 | 九齿 provider 现状 | 本 PR / 后续 |
|---|---|---|---|
| 1 | SwiGLU `silu_and_mul`（每层 MLP） | 缺 | 本 PR 交付 `silu`（元素级，仅配置路线）；**融合版 `silu_and_mul` 九齿 kernel = P1** |
| 2 | `qk_norm`（每层） | 现成 `fused_qk_norm` / `fused_qk_rms_norm` | 直接纳入基准对比 |
| 3 | 大 GEMM（27B dense 权重访存） | 上游 matmul 路线 | P2（与 P1 融合算子联动评估） |

## 3. 本 PR 改动

- 新增 `src/ninetoothed/ops/silu/`：`build.py`（仅配置路线，复用 ntops `silu` premake，ndim 2–4 × fp32/fp16/bf16 共 9 配置，block_size 1024）+ `silu.h`（slot-9 wrapper，契约与 `src/base/silu.h` 对齐）。
- 默认零影响：纯新增文件，不改任何既有算子/接口/调用路径。
- 配套：`docs/competition/silu_n0_parity.py`（N0 对拍脚本，numpy 自包含）、`HONOR_CODE.md` / `REFERENCE.md`（仓库根）。

## 4. 验证状态（诚实口径）

| 项 | 状态 | 说明 |
|---|---|---|
| `py_compile` build.py | ✅ | 本地通过 |
| premake 接受 9 配置（stub 桩法） | ✅ | fake ninetoothed 记录调用，真 ntops `silu.premake` 被调用成功 |
| N0 数值对拍 | ✅ **36/36** | `python3 docs/competition/silu_n0_parity.py`；判据 `rel·\|ref\| + 绝对地板`（x∈[-10,10]；含非对齐尾块） |
| SSA 降级 / C++ dispatcher 签名 | ⏳ 待 GPU | `NOTE(verify-on-gpu)` |
| kernel 数值对拍 / 端到端计时 | ⏳ 待算力 | TTFT/TPOT/吞吐/显存，固定 batch/seq、3 次均值口径 |

## 5. 基线与计时协议（算力到位后执行）

- 平台：6 平台（英伟达/昇腾/天数/沐曦/摩尔/海光）可自选其一或多个，评分综合考量。
- 固定 batch/seq，warm-up 后 3 次均值；对比表注明 batch/warm-up/迭代数；正确性以官方逐 token 复测口径为准。

## 6. 计划

P0：基线期确认 model_type 映射（§1 风险项）→ P1：`silu_and_mul` 融合版九齿 kernel → profile 定稿热点 → M6 计时 → 更新本 PR 数据。
