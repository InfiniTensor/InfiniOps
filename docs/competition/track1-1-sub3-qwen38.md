# 赛道 1 · 赛题 1-1 子题 3 · `Qwen3.8-27B` 九齿优化方案（PR 稿）

> 提交人：yanggg1133 ｜ 2026-12-25 ｜ 上游基线 `InfiniOps` master `b4ad71b`
> 模型：https://huggingface.co/Qwen/Qwen3.8-27B
> 状态：**提交态 PR**——算子层交付物已就绪，GPU 端编译/运行/计时 0 次（全部 `NOTE(verify-on-gpu)` / "待实测"，不虚构数字）。

## 1. 模型事实与可行性（P0 风险项已定案：model_type = qwen3_5，基线可直接跑）

**来源**：`hf-mirror.com/Qwen/Qwen3.8-27B/raw/main/config.json`（2026-12-27 实读）+ `InfiniLM` main `b4ad71b` 源码核对。

| 项 | 实测值 |
|---|---|
| `model_type` | **`qwen3_5`**（InfiniLM 已注册，`INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(qwen3_5, Qwen35ForCausalLM, create_qwen3_5_model_config)`） |
| `architectures` | `Qwen3_5ForConditionalGeneration` |
| 文本层数 / 隐藏维 | 64 层 / hidden 5120 / intermediate 17408 |
| 注意力 | 24 Q heads / 4 KV heads / head_dim 256；`layer_types` = **GDN 线性注意力 ×3 + 全注意力 ×1**（`full_attention_interval=4`，16 层全注意力 + 48 层线性注意力） |
| 线性注意力 | `linear_num_key_heads=16`、`linear_num_value_heads=48`；`attn_output_gate=True` |
| 上下文 / MTP | `max_position_embeddings=262144`；`mtp_num_hidden_layers=1` |
| 视觉塔 | `vision_config`：**hidden 1152 / depth 27 / num_heads 16 / patch_size 16**（与子题 2 的 SigLIP 同构！） |
| 其他 | `tie_word_embeddings=False`；`vocab_size=248320` |

**结论（P0 关闭）**：
1. **不需要新模型注册/适配**——InfiniLM 已有 `qwen3_5` 实现，且源码实证它支持 `layer_types=linear_attention/full_attention`（`qwen3_5_decoderLayer.hpp` 复用 `qwen3_next_gated_deltanet`）、支持 `vision_config`（`qwen3_5_model.cpp` `bind_child("visual", ...)`）。基线可直接跑。
2. **不是纯文本 dense 27B**——原推断错误已修正：Qwen3.8-27B 是 **Qwen3_5 架构的混合注意力（GDN 线性注意力 + 全注意力）+ 视觉塔**模型（`language_model_only=false`）。
3. **重大复用机会**：视觉塔 `hidden=1152/depth=27/heads=16/patch16` 与子题 2 MiniCPM-V-2_6 的 SigLIP 完全同构 → **子题 2 的 K1 layer_norm / K2 gelu / K3 fused_add_layer_norm 可直接用于子题 3 的视觉塔**；文本侧热点（GDN 线性注意力 + SwiGLU）与子题 1 同源。
4. 仍待算力：基线实测（首 token、吞吐）、profile 定稿热点排行。

## 2. 热点排序（静态推断，**未 profile**，算力到位后重排定稿）

| 序 | 热点 | 九齿 provider 现状 | 本 PR / 后续 |
|---|---|---|---|
| 1 | SwiGLU `silu_and_mul`（每层 MLP） | 缺 | 本 PR 交付 `silu`（元素级）+ **融合版 `silu_and_mul` 九齿 kernel（`src/ninetoothed/ops/silu_and_mul/`）**：输入 `[..., 2H]` → 输出 `[..., H]`，wrapper 切 gate/up 双视图，9 配置 SSA 降级全过 + C++ dispatcher 签名核对 + N0 99/99 |
| 2 | `qk_norm`（每层） | 现成 `fused_qk_norm` / `fused_qk_rms_norm` | 直接纳入基准对比 |
| 3 | 视觉塔 K1/K2/K3（复用子题 2 交付物） | 本 PR 系列已含（子题 2 PR #1127） | 子题 3 直接复用，profile 后定优先级 |
| 4 | 大 GEMM / GDN 线性注意力 | 上游 GDN 实现 | P2 |

## 3. 本 PR 改动

- 新增 `src/ninetoothed/ops/silu/`：`build.py`（仅配置路线，复用 ntops `silu` premake，ndim 2–4 × fp32/fp16/bf16 共 9 配置，block_size 1024）+ `silu.h`（slot-9 wrapper，契约与 `src/base/silu.h` 对齐）。
- 默认零影响：纯新增文件，不改任何既有算子/接口/调用路径。
- 配套：`docs/competition/silu_n0_parity.py`（N0 对拍脚本，numpy 自包含）、`HONOR_CODE.md` / `REFERENCE.md`（仓库根）。

## 4. 验证状态（诚实口径）

| 项 | 状态 | 说明 |
|---|---|---|
| `py_compile` build.py | ✅ | 本地通过 |
| premake 接受 9 配置（stub 桩法） | ✅ | fake ninetoothed 记录调用，真 ntops `silu.premake` 被调用成功 |
| N0 数值对拍 | ✅ **silu 81/81，silu_and_mul 99/99**（含 18 项融合不变式） | `python3 docs/competition/silu_n0_parity.py` / `silu_and_mul_n0_parity.py`；判据 `rel·\|ref\| + 绝对地板`（x∈[-10,10]；含非对齐尾块、极小/奇数形状） |
| SSA 降级 / C++ dispatcher 签名 | ⏳ 待 GPU | `NOTE(verify-on-gpu)` |
| kernel 数值对拍 / 端到端计时 | ⏳ 待算力 | TTFT/TPOT/吞吐/显存，固定 batch/seq、3 次均值口径 |

## 5. 基线与计时协议（算力到位后执行）

- 平台：6 平台（英伟达/昇腾/天数/沐曦/摩尔/海光）可自选其一或多个，评分综合考量。
- 固定 batch/seq，warm-up 后 3 次均值；对比表注明 batch/warm-up/迭代数；正确性以官方复测口径为准（**MMLU 总准确率，绝对差 ≤ 1 个百分点**）。

## 6. 计划

P0 已关闭（model_type=qwen3_5）→ P1：`silu_and_mul` 融合版九齿 kernel → profile 定稿热点 → M6 计时 → 更新本 PR 数据。
