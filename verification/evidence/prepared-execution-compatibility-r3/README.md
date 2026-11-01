# r3 prepared 执行协议兼容性缺口

结论：已通过同源公共 API 程序确认两类功能回退，优先级高于性能优化。本次没有修改旧 SDK、候选 SDK 或生产代码。两版使用 ABI0 编译，真实加载路径、源码与二进制哈希、编译和运行日志均保留。`local-integrity.json` 核验了下载后的源码与程序哈希。

旧版核心库为 `28b6b61a66fa83688a79a613b33ddaf69b56e9acc9b7da2685d9666742e9ac1a`；r3 为 `a85289fdfdf68080add7c017b12929e8a4c70a63178766796b29d4ec26212f9f`。以下实际执行均为 CPU float32；CUDA 分类属于固定源码审查，不能当作 GPU 动态参数实测结果。

## 同一重载的执行时参数

| 准备后改变的参数 | 旧版实际结果 | r3 实际结果 |
|---|---|---|
| Add alpha 1→2 | 接受，输出 `[5,11]` | 拒绝：prepared tensor metadata changed |
| RmsNorm eps .25→1.25 | 接受，输出 `[.4,1.2]` | 同上 |
| Gemm alpha 1→2 | 接受，输出 `[12]` | 同上 |
| Gemm beta 0→3 | 接受，但固定版本忽略 beta，输出 `[6]` | 同上 |
| Gemm 方阵 trans_a 0→1 | 接受，输出 `[26,30,38,44]` | 同上 |
| Fill value 1→2（负对照） | 原 provider 已拒绝：CPU Fill metadata/value changed after Make | metadata guard 拒绝 |

所有标为接受的旧版输出都与独立预期比较，不是直接把实际输出当作 golden。Gemm 的方阵实例只证明该合法尺寸下可改变转置参数；不能外推为任意尺寸均可切换。

根因：当前 prepare metadata 同时包含所有标量，并被 `Plan::run` 用作执行时完全相等检查。构造参数的缓存身份与已准备实例的执行约束并不是同一个概念。

## 同一实例的跨重载调用

| Prepare → execute | 旧版实际结果 | r3 实际结果 |
|---|---|---|
| Add full Make(alpha=2) → short execute | 输出 `[3,7]`；短重载使用 1 | 拒绝：prepared overload differs from invocation |
| RmsNorm full Make(eps=.25) → short execute | 输出约 `[.436436,1.30931]`；保留构造 eps | 同上 |
| Gemm full Make(alpha=2) → short execute | 输出 `[12]`；保留构造 alpha | 同上 |

根因：`compat::invoke` 按调用重载执行 `dynamic_cast<StoredPlan<Contract>>`，而旧对象可通过 Key 的其他正式重载执行。三个短重载的默认语义不同，统一补默认值、重新选择 provider 或重新创建计划都不能保证保持旧行为。

## 固定源码中的参数分类（有限审查）

这不是 64 个 provider 全部字段的完整认证清单。

| 分类 | 例子与源码证据 |
|---|---|
| 执行时使用当前值 | CPU Add `native/cpu/ops/add/add.h:25,63`；CPU RmsNorm `native/cpu/ops/rms_norm/rms_norm.h:20,57`；CUDA Add `native/cuda/ops/add/kernel.h:66,95`；CUDA RmsNorm 将当前 eps 传给内核 |
| 当前值覆盖构造默认 | CPU Gemm `native/cpu/ops/gemm/gemm.h:58`，CUDA BlasGemm `native/cuda/ops/gemm/blas.h:49` 使用 `alpha.value_or(alpha_)` |
| 有条件动态 | Gemm 的 transpose 读取当前 optional 值，但 m/n/k、leading dimension、batch stride 等来自构造阶段；必须区分合法变更与失配布局 |
| 构造固定且 provider 明确拒绝变化 | CPU Fill `native/cpu/ops/fill/fill.h:40`；CPU RowL2Normalize `native/cpu/ops/row_l2_normalize/row_l2_normalize.h:39`；NVIDIA LayerNorm `native/cuda/nvidia/ops/layer_norm/kernel.h:136`；NVIDIA Pad `native/cuda/nvidia/ops/pad/kernel.h:114` |
| 构造固定，执行时对应实参被忽略 | CudaSoftmax dim/dtype `native/cuda/ops/softmax/kernel.h:72,97`；CudaFusedAddRmsNorm epsilon `native/cuda/ops/fused_add_rms_norm/kernel.h:22,45` |
| 固定版本本来就忽略 | Gemm beta：公共 `base/gemm.h:135` 的 EffectiveBeta 恒返回 0，且 C 输入尚不支持；不能“修兼容”时顺带改变该行为 |
| 同契约不同 provider 行为不同 | CPU Fill 拒绝 value 变化，CUDA Fill 在 `native/cuda/ops/fill/kernel.h:82` 将本次 value 传入内核。因此不能仅按算子名全局标记参数是否动态 |

表中 native 路径相对于 `providers/lm_native/src/`，公共 base 路径相对于 `compatibility/infiniops-1ca4777/src/`；这些文件受固定源清单约束。Sampling 也不能概括为所有非 Tensor 参数动态：固定实现检查 filter_apply_order 和 deterministic 不变，seed/offset 才是已知动态字段。

## 修复边界建议

保留完整构造参数的 Call 缓存键，单独定义 prepared 实例的执行协议。新的 typed Plan 继续使用严格元数据约束；已锁定的 legacy provider 可通过同一 Registry/Plan 中的执行族适配接口，调用已选中的同一个原 native 对象，保持它本身的拒绝、忽略、动态参数和跨重载默认行为。

执行族适配不得重新选择 provider、重新 prepare、建立第二缓存或复制一个 native 对象。构造时 CanMake 不能当作执行重载的支持判定。应保留设备身份、workspace、生命周期、不可重入和异常不重试边界；普通外部 provider 默认不能获得此兼容资格。若需要额外的结构校验，应定义执行族的不变量，不能重新套用构造参数完全相等。

验收应先重跑本目录同源正例和原版负对照，再补全反向短 Make→长 execute、动态地址、Handle/非零 workspace、跨设备拒绝及原计划资源生命周期。性能资格在这些兼容回归闭环后继续。
