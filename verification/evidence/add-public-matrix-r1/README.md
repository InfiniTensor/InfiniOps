# Add 私有执行适配前的公共接口参考矩阵

2026-11-01 在 26 节点使用同一份公共 API 测试源码，先校准固定旧 SDK，再运行冻结 r7。这里没有执行新 Add adapter 候选，也不授予性能或全支持域资格。

最终源码 SHA256 为 `bc1e6ea0a2a6d31d55f8bbc7cd92232f84bc832df29bab4a300b164a386a8a65`，对应仓库 `tests/test_add_public_matrix.cc` 与 [attempt-3/test_add_public_matrix.cc](attempt-3/test_add_public_matrix.cc)。候选运行前已经冻结源码和 oracle。

| SDK | CPU | A100 GPU 0 | Ops DSO SHA256 |
| --- | --- | --- | --- |
| 固定旧版 | 164/164 | 164/164 | `28b6b61a66fa83688a79a613b33ddaf69b56e9acc9b7da2685d9666742e9ac1a` |
| 冻结 r7 | 164/164 | 164/164 | `ed94c43e52a60e4e16698afe4ec5e3a00ee7f553b142dcabdb5f51c0aa622eab` |

四次执行均覆盖 12 dtype。两 SDK 共用 RT 身份 `978ac21c8a2f5c9406a41c870cc4ba8835aa32abf8713328145507a7d7ccf39a`；Ops/RT 字节在运行前后不变。编译、加载路径和逐程序结果见 [attempt-3/report.json](attempt-3/report.json)，原始逐用例日志均保留。CPU 使用 GCC 13.3、C++17、ABI0、OMP=1；GPU 使用 CUDA 12.9/A100。

164 项包括：12 dtype 的 2×2 full/short 准备和执行、两种 Call、四种 exact-alias、stride/broadcast、rank 10 准备视图与缓冲区销毁后不同地址重绑、空输出、标量；有符号/无符号 64-bit 大于 double 精确整数范围的数据；四种浮点的 NaN/Inf/signed-zero/subnormal 与抵消舍入；TensorLike 自有返回值/显式输出，以及派生 Handle Clone 的所有权、异常、空 Clone、手工 stream 和 GPU Graph。

exact-alias 用例是完整重合的 `out=input` 或 `out=other`；没有据此承诺部分重叠、广播重叠、任意 dtype/layout 或其他 GPU 架构。测试不访问 provider 私有头；预期值由原始 host 输入独立计算，输入、输出 guard 和未被写入的输入同时核对。浮点有限值与零严格按字节比较，NaN 按分类比较，未放宽数值容差。

## 保留的失败与 oracle 固定过程

1. [attempt-1](attempt-1/report.json)：旧 SDK 对 Derived Handle 的 variadic const overload 有编译歧义。测试改用 `static_cast<const Handle&>` 选择原公共 Handle overload，仍通过虚函数调用派生 `Clone`；SDK 源码未改。
2. [attempt-2](attempt-2/report.json)：旧 CPU 164 项通过，旧 GPU 在 f64 最小 subnormal 用例遇到原 oracle 与旧实现的舍入差异。原 oracle 强制所有浮点两步舍入。检查冻结设备 SASS 后确认原 GPU f64 是 `DFMA`；这属于 oracle 修正，并非候选容差调整。原失败日志保留。
3. [attempt-3](attempt-3/report.json)：固定下述规则，增加 `-1 + (1+epsilon)*(1-epsilon)` 抵消用例后，先旧 CPU/GPU、再 r7 CPU/GPU 全部通过。整个固定过程未读取候选执行结果。

| 域 | 固定 host oracle | 固定设备依据 |
| --- | --- | --- |
| CPU f32/f64 | volatile 中间乘法、再加法，保留两次舍入 | 原 CPU Compute 算式与该基线 CPU 构建；旧版抵消/特殊值实测 |
| GPU f32 | 独立乘法后加法 | `FMUL` + `FADD`，原源码显式 `__fmul_rn` / `__fadd_rn` |
| GPU f64 | host `std::fma(alpha, other, input)` | `DFMA` |
| GPU f16/bf16 | float `std::fma` 后按目标格式转换 | `FFMA` 后格式转换 |
| CPU f16/bf16 | float 两步运算后按目标格式转换 | 原 CPU Compute 的 ComputeType=float |

SASS 摘录及其源日志哈希保存在 [oracle-policy.json](oracle-policy.json)。摘录来自受控实验的 control SASS；它的全部 60 个 Add 指令片段已经与真实 r7 和 borrowed 逐字核对，见 [设备指令比较](../add-execution-abi-r1/device-product-comparison/report.json)。这不代表在不同编译器/flags/架构上可以沿用同一 oracle；该域必须重新核对。

## 证据完整性

原始归档 [evidence.tar.gz](evidence.tar.gz) SHA256 为 `97be4d1a7ac9d9ca8e119ca9b6523e63560e7d5ee5efb77f51ebf9b6707531e5`，包含三次尝试的原始源码、编译命令/失败日志、可执行文件和报告。[SHA256.json](SHA256.json) 中 26 个原始文件已全部下载验哈希；后加的本说明及 oracle 政策不改写原始记录。
