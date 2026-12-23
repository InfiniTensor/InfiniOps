# InfiniOps-next 与 master 的能力差异

## 当前兼容层增量

对照 master `4d32ac4`，本轮保留固定旧版的调用方式，并补充三组接口。

| 接口 | 可用范围 |
| --- | --- |
| `PagedCacheHeadMajorLayoutOf` 和 `PagedCacheHeadMajorLayout` | 安装头可独立查询。RT 含昆仑枚举时识别其布局，旧 RT 仍可编译。平台实现与 KV 执行需另验。 |
| `CausalConv1d` | 保留旧签名，新增显式 `apply_silu`。NVIDIA LM 配方支持 K4 激活路径，重用对象时可切换开关。图重放要求捕获的开关保持不变。 |
| `RecurrentGatedDeltaRule` | 两种 decode 参数顺序共用原实现及布局检查。NVIDIA LM 配方另支持 packed 调用，限定 128 宽的头和 FP32 状态。 |

这些接口与固定版 InfiniLM 的兼容性可以独立验证。master `664ad7a` 新增的
Qwen4 专用算子、其他平台实现和完整模型配方仍需单独移植、验证。
下文记录早期对照的版本和范围，历史条目不代表当前全部差异。

## 历史增量审核范围

本次审核分支保留 `InfiniOps-next` 原历史，未合入 master。下文中的历史重放发生在
独立开发目录。对齐上游时还需处理 [9d38d24 至 9ebedc4 的 12 个提交](https://github.com/InfiniTensor/InfiniOps/compare/9d38d24...9ebedc4)。
优先核对昇腾分页 Attention 和 KV 的图重放、海光 DTK 26.10 和图解码、寒武纪分页
Attention、CUDA BF16 SiLU。新增 ATen、Clover、天数和 Mars 路径单列移植。
合入上游前需保留现有构建、发布和 CI 入口，逐项核对尚未迁移的接口。

## 原始对照

对照 master `9d38d24962e57e12f1d246ba0fbfa7df42a137cc` 和验收后的
InfiniOps-next `cc775aa31429cbf6110a219fcdd879417f1ca6bc`。
冻结旧接口的来源是 `1ca4777610d77e9063fffdb975ab35da8466104d`，
到此次 master 有 39 个提交。两条开发历史原先没有共同祖先。将已审核树重放到
master 上统一了历史归属。下表仍按各自实际构建内容判断能力。

## 差异账本

| 范围 | master 中的能力 | InfiniOps-next 的明确状态 |
| --- | --- | --- |
| 平台 | 另有昆仑 XPU、Iluvatar、T-Head、Moore、Mars 构建入口 | 基础版覆盖 CPU 和 NVIDIA、昇腾、寒武纪、沐曦、海光的固定配方。昆仑缺设备映射、配套 RT、平台包和实测，master 的 23 项算子配置仍未接入，布局查询已补。其他四个后端未交付相应配方。设备名称可识别不代表能运行 |
| 新公开入口 | 相对冻结源，新增六个 base 头，分别为 FusedQkNorm、FusedQkRmsNorm、MatmulWeightNz、TransMatmulWeightNz、MaxPool2d、OnnxGather。另有 `PagedCacheHeadMajorLayoutOf` | MaxPool2d 已有独立 typed 契约和实现，需对照 master 旧签名、默认与支持域。其余五个没有对应名称的现代契约或固定旧映射。KV layout 公开查询现已提供 |
| NVIDIA | 021 的 QK 归一化及 MLA；公开 NZ Matmul 入口；CUDA 13 的 Marlin 构建适配；Residual RMSNorm 向量化 | 基础版已有固定 SM80 的 Attention、W4 和归一化。021、NZ 接口、CUDA 13 重建和新增快路尚未获本版资格 |
| 昇腾 | 310P 模型算子；FM9G70 分页 Attention、KV 写入与 NZ 权重路径；新 ATen stream 处理 | 已有固定版 Qwen3 BF16 推理及 Tensor Graph/eager。310P 与 FM9G70 新域未覆盖。已有同名 cache 和 GEMM 需比较布局、精度和 stream 语义 |
| 寒武纪 | CNNL 变长 Attention、卷积和 TopK Softmax 含 16 位适配 | 已有 CNNL 变长 Attention 源码和若干 Tensor/provider 路径。需直接对照 CNNL 版本、精度、长度、mask 与 workspace。TopK/卷积同名入口和 Tensor 的 legacy 路径只能证明已有范围 |
| 沐曦 | 021 原生 MLA、DeepSeekMoE、标量 Mul；VideoNSA 的变长 Attention、Cat、Sum、Take；扩展 MoE、GDN 和量化 | 基础版有固定 BF16 Qwen3、已有 linked attention 及部分同名实现。原生 MLA、021/VideoNSA、状态和量化组合缺同域对照。沐曦固定 RT 的旧配方继续不支持 Graph 捕获 |
| 海光 | CUDA-style Residual RMSNorm 向量化与新的通用 ATen 变更 | 已有固定 DTK 的 RMSNorm 实现和小 Llama/Tensor 验证。新向量化路径、支持域，以及更宽的 LM Graph 和并行组合需单独验证 |
| CPU 与非 LM | 检索 encoder、Cast/RMSNorm 扩展、ONNX Gather、MaxPool2d、native Linear/Matmul、Embedding 并行化与 fused residual RMSNorm | 已有多个独立 typed 契约和 Tensor 路径。新增旧调用面、算法域和性能差异逐项核对，不能从同名函数推导等价 |
| 构建和消费 | `WITH_*`、`INFINI_OPS_OPS` 裁剪、Python wheel／绑定、Torch/linked、NineToothed/Triton JIT、原 CI | 新版使用 CMake 选定源码包及固定发布配方，有 opt-in 的 Triton AOT 和组合例子。master 的配置格式、通用 Python 发行、全部旧生成后端和发布 CI 仍需决定兼容方案 |

master 的 `src/base/` 有 575 个直接头文件，InfiniOps-next 有 97 份公共契约 JSON。
两者分别按旧 C++ 声明文件和现代版本化契约计数，既有 Tensor 生成兼容层也有自己的输入。
因此缺口要按 **签名／重载、设备、实现槽、dtype 与布局、实际执行** 登记。
公开声明、实现存在、配方启用及实机验收分别记录。

关键 master 变更
[昆仑 23 项](https://github.com/InfiniTensor/InfiniOps/commit/381326d) ·
[昆仑 KV 布局](https://github.com/InfiniTensor/InfiniOps/commit/9d38d24) ·
[021 NVIDIA](https://github.com/InfiniTensor/InfiniOps/commit/cfdb8d5) ·
[CUDA 13 Marlin](https://github.com/InfiniTensor/InfiniOps/commit/a4b11fb) ·
[昇腾分页服务](https://github.com/InfiniTensor/InfiniOps/commit/c630ee5) ·
[寒武纪 CNNL Attention](https://github.com/InfiniTensor/InfiniOps/commit/d552d99) ·
[沐曦 021](https://github.com/InfiniTensor/InfiniOps/commit/4cc48dc) ·
[沐曦 VideoNSA](https://github.com/InfiniTensor/InfiniOps/commit/c81cd47) ·
[NVIDIA/海光归一化](https://github.com/InfiniTensor/InfiniOps/commit/27a6393) ·
[检索 encoder](https://github.com/InfiniTensor/InfiniOps/commit/673ca66)。

## 下一步实施顺序

1. **冻结 master 增量与必要回归。** 从上表的 commit、公开头、包装生成输入及
   各实际配方抽取逐项对照清单。先保留五平台十份恢复点，加两个快速门槛，分别为
   纯 CPU 构建／安装后仓外消费和固定旧头／数字 slot 查询。设备验证继续在对应机器运行。
   同一批修复 `tools/verify_sdk.py` 的回归入口，令三文件验证适配可选 `package.json`，
   在临时源码闭包保留 `testing/`，并在 CLI 启动前定义套件结果检查函数。
2. **先补五平台当前直接影响使用的路径。** 给沐曦 021/VideoNSA、昇腾 FM9G70、
   寒武纪 CNNL/TopK、NVIDIA CUDA 13 分独立小批次。对同名能力先确定语义和支持域差异，
   再按 [开发规范](ADDING-OPERATORS.md) 移植。归一化、Embedding 等纯性能变化在结果、
   stream 和 Graph 等价后做有界 A/B，再决定是否更换默认。每批以对应框架零改重编、
   代表用例、原版回退和稳态对照收口。
3. **单独接昆仑。** 先锁支持 `kKunlun` 的 InfiniRT 和工具链。用 Add／Copy 证明
   平台包、外部消费和共享执行器。然后接当前 23 项实际配方，重点验证 head-major KV
   查询、页写入／重放及 InfiniLM 实际调用。新增查询兼容层映射实际布局能力。
4. **按调用方扩展旧接口与语言生态。** 优先补检索 encoder 和实际缺少的签名/slot。
   Python、NineToothed、运行期 Triton 以及其他平台各自用固定消费样例推进。
   现有 AOT/组合和实验性调优的测试继续独立于生产默认选择。

本次 rebase 保留稳定版源树和旧回退点。上述移植与设备验证在后续独立批次完成，
master 及已经发布的五平台 SDK 继续保留各自的支持范围。
