# 六平台适配状态表（赛制要求六平台均须实测）

> 依据：InfiniOps `src/device.h:16-19` 的 `Device::Type` 枚举 + `src/native/<backend>/ops/` 目录实读；
> `--device` 取值来自 InfiniLM `python/infinilm/_core/device.py` 的 `_TYPE_ALIASES`（实测存在的字符串）。
> 注：三个子题的算子不同——**子题1/3** 交付 `silu` + `silu_and_mul`；**子题2** 交付 `layer_norm` + `gelu` + `fused_add_layer_norm`。
> 结论：**本 PR 目前只有 NVIDIA 侧的 slot-9 实现**（wrapper 特化为 `Operator<X, Device::Type::kNvidia, 9>`），
> 其余五平台**尚未接入**，因此六平台的正确性（MMLU）与性能数据**全部待实测**。

| 赛制平台 | InfiniOps `Device::Type` | InfiniLM `--device` 取值 | 本 PR 的 slot-9 provider | native（slot-0）侧现状 | 真机状态 |
|---|---|---|---|---|---|
| 英伟达 | `kNvidia` | `nvidia`（别名 `cuda`） | ✅ 本 PR 的算子均已特化（见上方注：子题1/3 为 silu+silu_and_mul；子题2 为 layer_norm+gelu+fused_add_layer_norm） | 齐全 | ⏳ 待实测 |
| 昇腾 | `kAscend` | `ascend`（别名 `npu`） | ❌ 未特化 | `silu_and_mul` ✅；`layer_norm` / `gelu` / `silu` / `fused_add_layer_norm` ❌ 缺 | ⏳ 待实测 |
| 天数智芯 | `kIluvatar` | `iluvatar` | ❌ 未特化 | `gelu` / `silu` / `silu_and_mul` ✅；`layer_norm` / `fused_add_layer_norm` ❌ 缺 | ⏳ 待实测 |
| 沐曦 | `kMetax` | `metax` | ❌ 未特化 | `layer_norm` / `gelu` / `silu` / `silu_and_mul` ✅；`fused_add_layer_norm` ❌ 缺 | ⏳ 待实测 |
| 摩尔线程 | `kMoore` | `moore`（别名 `musa`） | ❌ 未特化 | `gelu` / `silu` / `silu_and_mul` ✅；`layer_norm` / `fused_add_layer_norm` ❌ 缺 | ⏳ 待实测 |
| 海光 | `kHygon` | `hygon` | ❌ 未特化 | `gelu` / `silu` / `silu_and_mul` ✅；`layer_norm` / `fused_add_layer_norm` ❌ 缺 | ⏳ 待实测 |

## 要接入其余五平台，需要做什么（待评估，未实施）

1. 每个算子新增一套 `Operator<X, Device::Type::k<Platform>, 9>` 特化（断言逻辑与 NVIDIA 版一致，可抽基类复用）。
2. `build.py` 增加该平台的 codegen 分支——当前全部写死 `caller="cuda"`；且 CI 锁定的 ninetoothed `bf8d7c4`
   **没有 AscendC/BangC 后端**（`4295e9c` 之后才加入），走昇腾/沐曦需要上调锁定 revision。
3. `CMakeLists.txt` 目前的守卫只允许 `WITH_NINETOOTHED` + `WITH_NVIDIA` 组合（见 `CMakeLists.txt:431-433`）。
4. 上述全部需要真机编译与验证 → 现阶段一律 `NOTE(verify-on-gpu)`，**不虚构任何平台数据**。

## 诚实声明

本表只描述"有没有实现"，不代表任何性能结论。赛制要求"六平台均须纳入测试，不得以未参评或填报 0 分代替"，
本 PR 当前在其余五平台为**未接入**状态，需在算力到位后补齐，或按官方口径如实说明。
