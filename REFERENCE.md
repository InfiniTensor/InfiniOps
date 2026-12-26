# REFERENCE.md · 引用与来源清单（赛道 1 · 九齿开发 · 赛题 1-1 子题 2）

> 原则：凡本作品使用、对照或改写的第三方代码与资料，逐项列出来源与许可；仅"思路借鉴"也标注。
> 版本基准：`InfiniOps` master `b4ad71b`（本 PR 基线）。

## 1. 上游源码（以参赛仓库实际 LICENSE 为准）

| # | 路径 / 仓库 | 用途 | 位置锚点 |
|---|---|---|---|
| 1 | `InfiniOps` `src/ninetoothed/ops/rms_norm/`、`src/ninetoothed/ops/fused_add_rms_norm/` | slot-9 provider 既有模式：`build.py` 配置表 + wrapper 头文件，经 `ntops.kernels.<name>.premake` 生成；本 PR 三个算子与其逐结构对齐 | 本 PR 新增 `layer_norm/` `gelu/` `fused_add_layer_norm/` |
| 2 | `InfiniOps` `src/base/fused_add_rms_norm.h` | K3 基类 `src/base/fused_add_layer_norm.h` 的原地契约与构造断言参照（新增 mean 减除 + 可选 bias） | K3 基类 commit |
| 3 | `InfiniTensor/ntops.lab` @ `82cba6c`（CI 锁定，见 `.github/ci_config.yml`） | `layer_norm` / `gelu`(erf/tanh) 现成 premake 的复用来源；layer_norm premake 做了两处必要适配（constexpr 标量→运行期 int64、`normalized_shape` tuple→wrapper 绑定单尾维），适配后 kernel 对任意归一化宽度通用 | `src/ninetoothed/ops/layer_norm/build.py` |
| 4 | `InfiniTensor/ninetoothed` @ `bf8d7c4`（CI 锁定） | 代码生成/SSA 降级/C++ dispatcher 输出链路（本地桩验证工具链） | 验证方法学 |

## 2. 模型与配置

| # | 来源 | 用途 |
|---|---|---|
| 1 | `openbmb/MiniCPM-V-2_6`（经 ModelScope 镜像取源） | 子题 2 目标模型；视觉编码器 SigLIP `hidden_size=1152`（非 2 的幂 → 尾 tile 掩码路径）、980 位置编码表/448 切片尺度等口径 |

## 3. 验证材料（参赛方自有，非上游代码）

| # | 材料 | 口径 |
|---|---|---|
| 1 | N0 对拍参考 `n0_parity` / `n0_reference`（CPU，numpy fp64 + 三 dtype 量化模拟） | 全量 438/438（含 residual_out 逐位断言、非对齐尾块 N∈{1024,1025}、边界 20 项） |
| 2 | 桩编译闭环证据（SSA 降级 triton.py 产物 ×3、C++ dispatcher 真实签名 K1 6 张量 / K3 7 张量） | R0 重放归档，可 `git am` 重现（7 文件 +588 行，与本 PR 代码一致） |
| 3 | 第三方库：`triton` 3.9.0 / `torch` 2.16.0（隔离 venv，锁定版 ninetoothed/ntops） | 仅本地验证环境，不入本 PR 代码路径 |

## 4. 未验证项（诚实声明）

- 全部 kernel **未经 GPU 编译/运行**（本地无 CUDA/Triton 工具链）：launcher 签名、尾 tile 掩码行为、计时均为 `NOTE(verify-on-gpu)` / "待实测"。
- K2 gelu 的 dispatcher 真实签名为桩环境假错残留项，真机同法可 5 分钟复核。
