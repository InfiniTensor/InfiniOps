# REFERENCE.md · 引用与来源清单（赛道 1 · 九齿开发 · 赛题 1-1 子题 1）

> 原则：凡本作品使用、对照或改写的第三方代码与资料，逐项列出来源与许可；仅"思路借鉴"也标注。
> 版本基准：`InfiniOps` master `b4ad71b`（本 PR 基线）。

## 1. 上游源码（以参赛仓库实际 LICENSE 为准）

| # | 路径 / 仓库 | 用途 | 位置锚点 |
|---|---|---|---|
| 1 | `InfiniOps` `src/ninetoothed/ops/rms_norm/`、`src/ninetoothed/ops/gelu`（上游 4 个既有 provider 算子模式） | slot-9 provider 既有模式：`build.py` 配置表 + wrapper 头文件；本 PR `silu` 与其逐结构对齐 | `src/ninetoothed/ops/silu/build.py` |
| 2 | `InfiniOps` `src/base/silu.h` | `Silu` 基类契约（同 shape、同 dtype、fp16/bf16/fp32/fp64），wrapper 断言与其对齐 | `src/ninetoothed/ops/silu/silu.h` |
| 3 | `InfiniTensor/ntops.lab` @ `82cba6c`（CI 锁定，见 `.github/ci_config.yml`） | `ntops.kernels.silu.premake`（元素级 arrangement，`ninetoothed.language.exp/cast`）——"仅配置"路线来源 | `src/ninetoothed/ops/silu/build.py` |
| 4 | `InfiniTensor/ninetoothed` @ `bf8d7c4`（CI 锁定） | 代码生成/SSA 降级/C++ dispatcher 输出链路（本地桩验证工具链） | 验证方法学 |
| 5 | `InfiniLM` main `csrc/models/qwen3_next/` + `qwen3_next_allocate_kv_cache_tensors` | 子题 1 模型基线可行性（InfiniLM 已内置 qwen3_next 支持） | `docs/competition/track1-1-sub1-qwen3-next.md` §1 |

## 2. 模型与配置

| # | 来源 | 用途 |
|---|---|---|
| 1 | `Qwen/Qwen3-Next-80B-A3B-Instruct`（HuggingFace 官方页，config.json 已实读） | 子题 1 目标模型；`model_type=qwen3_next`、48 层、hidden 2048、16Q-2KV、head_dim 256、GDN×3+全注意力×1、MoE 512 experts/top-10、vocab 151936、hidden_act=silu；InfiniLM 已内置 `csrc/models/qwen3_next/` |

## 3. 验证材料（参赛方自有，非上游代码）

| # | 材料 | 口径 |
|---|---|---|
| 1 | `docs/competition/silu_n0_parity.py`（本 PR 内，numpy 自包含） | N0 81/81；判据 `rel·\|ref\| + 32×最小正规数`（rel：fp32 1e-5 / fp16 5e-3 / bf16 1.5e-2，x∈[-10,10]，含非对齐尾块） |
| 2 | premake 桩烟测（fake ninetoothed 记录调用，真 ntops `silu.premake`） | 9 配置（ndim 2–4 × 3 dtype）接受通过；SSA/dispatcher 为 `NOTE(verify-on-gpu)` |
| 3 | `docs/competition/silu_and_mul_n0_parity.py` + `docs/competition/evidence/`（融合版 `silu_and_mul`） | N0 99/99；真实 ninetoothed `driver.lower()` 9/9 配置降级；kernel 编译/执行仍 `NOTE(verify-on-gpu)` |
| 4 | 第三方库：`numpy` ≥1.24（N0 脚本）；`triton`/`torch` 真机阶段（不入本 PR 代码路径） | BSD / 各自许可 |

## 4. 未验证项（诚实声明）

- `silu` kernel **未经 GPU 编译/运行**：SSA 降级、C++ dispatcher 签名、数值对拍、计时均为 `NOTE(verify-on-gpu)` / "待实测"。
- 融合版 `silu_and_mul` 九齿 kernel 已在本 PR 交付（`src/ninetoothed/ops/silu_and_mul/`，9 配置 SSA 降级 + dispatcher 签名 + N0 99/99）。
- 热点排行（SwiGLU > qk_norm > DeltaNet/MoE）为静态推断，未 profile；算力到位后重排定稿。
