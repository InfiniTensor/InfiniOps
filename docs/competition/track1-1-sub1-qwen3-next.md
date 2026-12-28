# 赛道 1 · 赛题 1-1 子题 1 · `Qwen3-Next-80B-A3B` 九齿优化方案（PR 稿）

> 提交人：yanggg1133 ｜ 2026-12-25 ｜ 上游基线 `InfiniOps` master `b4ad71b`
> 模型：https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct
> 状态：**提交态 PR**——算子层交付物已就绪，GPU 端编译/运行/计时 0 次（全部 `NOTE(verify-on-gpu)` / "待实测"，不虚构数字）。

## 1. 模型事实与可行性（config.json 实读，2026-12-27）

**来源**：`hf-mirror.com/Qwen/Qwen3-Next-80B-A3B-Instruct/raw/main/config.json` 实读 + `InfiniLM` main `b4ad71b` 源码核对。

**可行性确认**：InfiniLM 已内置 `csrc/models/qwen3_next/` 及自定义 KV 分配示例 `qwen3_next_allocate_kv_cache_tensors`（源码实证）→ **基线可直接在 InfiniLM 上跑，无需模型适配前置**。

| 项 | 实测值 |
|---|---|
| `model_type` | **`qwen3_next`**（InfiniLM 已注册 `INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(qwen3_next, ...)`） |
| `architectures` | `Qwen3NextForCausalLM` |
| 层数 / 隐藏维 | 48 层 / hidden **2048** / intermediate 5120 |
| 注意力 | 16 Q heads / 2 KV heads / head_dim 256；`full_attention_interval=4` → **GDN 线性注意力 ×3 + 全注意力 ×1**（12 层全注意力 + 36 层线性注意力） |
| 线性注意力 | `linear_num_key_heads=16`、`linear_num_value_heads=32`、`linear_key_head_dim=128`、`linear_value_head_dim=128`、`linear_conv_kernel_dim=4` |
| MoE | `num_experts=512`、`num_experts_per_tok=10`、`moe_intermediate_size=512`、`shared_expert_intermediate_size=512`（`decoder_sparse_step=1`） |
| 上下文 / 词表 | `max_position_embeddings=262144`、`vocab_size=151936`、`tie_word_embeddings=False` |
| 激活 | `hidden_act=silu`（SwiGLU：`silu(gate) * up`，上游以 `SiluAndMul` 融合契约 `src/base/silu_and_mul.h`：`input[..., 2H] → out[..., H]`） |

**与"待核"口径的关系**：本 PR 早先版本把上述字段标为"待核"；现已实读 config 全部落实（48 层、hidden 2048、MoE 512 experts/top-10、GDN×3 + 全注意力×1），与子题 3（`qwen3_5`，64 层 / hidden 5120 / GDN×3+全注意力×1）结构同源。

> **上游变动（2026-12-28，InfiniLM #688 `65d8bd1`）**：新增 `fuse_shared_expert_into_routed` 开关（**默认 false**）。开启后共享专家并入路由专家、激活改在 fused MoE runner 内部完成，`SiluAndMul` 调用点会消失；**默认路径不变**（仍由 `Qwen3NextSharedExpert::forward` 调用 `SiluAndMul`）。

## 2. 热点排序（静态推断，**未 profile**，算力到位后重排定稿）

| 序 | 热点 | 九齿 provider 现状 | 本 PR / 后续 |
|---|---|---|---|
| 1 | SwiGLU `silu_and_mul`（每层 1 次，**共享专家**；路由专家的激活在 `MoeFusedDense` 内部，不在 `SiluAndMul` 覆盖内——InfiniLM `qwen3_next_sparse_moe_block.cpp` `Qwen3NextSharedExpert::forward` 实读） | 缺 | 本 PR 交付 `silu`（元素级）+ **融合版 `silu_and_mul` 九齿 kernel（`src/ninetoothed/ops/silu_and_mul/`）**：输入 `[..., 2H]` → 输出 `[..., H]`，wrapper 切 gate/up 双视图（`fused_qk_rms_norm` 同款指针偏移），9 配置 SSA 降级全过 + C++ dispatcher 签名核对 + N0 99/99 |
| 2 | `qk_norm`（全注意力层） | 现成 `fused_qk_norm` / `fused_qk_rms_norm` | 直接纳入基准对比 |
| 3 | DeltaNet chunked scan / MoE group GEMM | 缺（大工程） | P2，依赖 P1 产出的生成链经验 |

## 3. 本 PR 改动

- 新增 `src/ninetoothed/ops/silu/`：`build.py`（仅配置路线，复用 ntops `silu` premake，ndim 2–4 × fp32/fp16/bf16 共 9 配置，block_size 1024）+ `silu.h`（slot-9 wrapper，契约与 `src/base/silu.h` 对齐：同 shape、同 dtype、rank 2–4）。
- 新增 `src/ninetoothed/ops/silu_and_mul/`（融合版 SwiGLU）：`build.py` 自研 premake（`[..., 2H] → [..., H]`，fp32 内 `gate*sigmoid(gate)*up` 再 cast）+ `silu_and_mul.h`（wrapper 按 `fused_qk_rms_norm` 同款指针偏移切 gate/up 双视图）。
- 默认零影响：纯新增文件，不改任何既有算子/接口/调用路径。
- 配套：`docs/competition/{silu_n0_parity.py,silu_and_mul_n0_parity.py}`（N0 对拍脚本，numpy 自包含）、`docs/competition/evidence/`（SSA 降级 + dispatcher 签名）、`HONOR_CODE.md` / `REFERENCE.md` / `NOTICE.md`（仓库根）。

## 4. 验证状态（诚实口径）

| 项 | 状态 | 说明 |
|---|---|---|
| `py_compile` build.py | ✅ | 本地通过 |
| premake 接受 9 配置（stub 桩法） | ✅ | fake ninetoothed 记录调用，真 ntops `silu.premake` 被调用成功 |
| N0 数值对拍 | ✅ **silu 81/81，silu_and_mul 99/99**（含 18 项融合不变式） | `python3 docs/competition/silu_n0_parity.py` / `silu_and_mul_n0_parity.py`；判据 `rel·\|ref\| + 绝对地板`（rel：fp32 1e-5 / fp16 5e-3 / bf16 1.5e-2；x∈[-10,10]；含非对齐尾块、极小/奇数形状、rank 2/3/4） |
| SSA 降级 / C++ dispatcher 签名 | ⏳ 待 GPU | `NOTE(verify-on-gpu)`（方法同子题 2 K1：本地桩可复现，真机 5 分钟级） |
| kernel 数值对拍 / 端到端计时 | ⏳ 待算力 | TTFT/TPOT/吞吐/显存，固定 batch/seq、3 次均值口径 |

## 5. 基线与计时协议（算力到位后执行）

- 平台：6 平台（英伟达/昇腾/天数/沐曦/摩尔/海光）可自选其一或多个，评分综合考量；按官方算力申请流程取机。
- 固定 batch/seq 长度，warm-up 后 3 次均值；对比表注明 batch/warm-up/迭代数；正确性以官方复测口径为准（**MMLU 总准确率，绝对差 ≤ 1 个百分点**）。

## 6. 计划

P1（算力到位）：profile 定稿热点排行 → 真机数值对拍（silu / silu_and_mul）→ M6 计时 → 更新本 PR 数据。
（融合版 `silu_and_mul` 九齿 kernel 已在本 PR 交付：9 配置 SSA 降级通过 + C++ dispatcher 签名核对 + N0 99/99。）
