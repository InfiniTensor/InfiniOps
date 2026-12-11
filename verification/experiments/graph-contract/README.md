# Graph 契约：固定源码审计与增量验收建议

不同来源的算子可以进入同一个 CUDA Graph，但必须共同满足同一 CUDA context、捕获流及依赖、资源存活和捕获支持条件。来源是 cuBLAS、手写 CUDA、外部源码包还是 DSL，并不单独决定能否组合。**不能承诺所有算子都能捕获；本份静态审计不授予任何混合 Graph 的运行资格，专项实测结果须绑定其实际制品和用例。**

本目录是只读审计和实施建议，不改变冻结产品，不占用 A100。`audit.py` 仅生成本目录的 `audit.json`；它校验固定五仓源码、65 个公共声明输入及 192 个导入文件的真实 SHA256，输出 53 个公共 key、64 个物理 provider 的逐项声明依据、行号和文件指纹。65 是公共输入文件数，不是 provider 数或 capture-safe 声明数。它不是 C++ 能力解释器，更不是 GPU 实测。运行方式：`python verification/experiments/graph-contract/audit.py`。

本次刷新发生在不可变 r30 源包捕获之后（6949 文件，SHA256 `2e1a80747c02387d2e9fe741e2550a2232eeeed5a53139e1f8f65ed9d4d4c12a`）。旧 G0 的工具、JSON、说明已逐字保存在 `verification/evidence/graph-g0-before-r30-refresh/`；r30 包中仍是那个历史检查点。本次更新只刷新当前转发层的文件摘要和行号，并补充 65 个公共输入的显式核验。65/192 个原始输入及 64 个物理实现的 bool 分类/返回表达式均未变化；新增 getter 和精确类型绑定使转发层文件 SHA 变化，并未改变 `capture_safe` 转发语句。差异逐项见 `refresh-r30.json`。这次 docs/verification 刷新不是 r16 构建、Graph 或性能结果。

审计基线为 LM `1b005e15ad3a0f965935a645d46f3b69abe12314`、旧 Ops `1ca4777610d77e9063fffdb975ab35da8466104d`；其余固定版本见 JSON。本次没有修改 LM 源码、脚本、旧 `capture_safe()` 返回值、默认 slot、内核算法、Graph 分段或执行路径。

## 1. 当前真正具备的能力

| 已注册物理实现 | 数量 | 源码结论 | 不代表什么 |
|---|---:|---|---|
| NVIDIA，返回常量 `true` | 33 | 31 个直接 override，Tril/Triu 继承 CudaTriangular 的 true | 不能证明所有 dtype/shape/stream/版本组合或混合 Graph 都经过捕获实测 |
| NVIDIA，实例条件 | 2 | Embedding 要求没有 max_norm；Cat 的快速路径为 true，否则由预备好的 Copy 子实例共同决定 | 不能按算子名字写全局 true，也不能只检查组合中的第一个子算子 |
| NVIDIA，继承默认 false | 16 | 当前不作捕获承诺 | 不等于数学上永远不能捕获，也不能因“看起来只是 launch”擅自改成 true |
| CPU，继承默认 false | 13 | 当前是 host 路径 | 不是 CUDA device Graph 节点资格 |

NVIDIA 默认 false 的 16 个实现是 Cast、CausalConv1d、ChunkGatedDeltaRule、DeepseekMoe、MambaSelectiveScan、MoeFusedDense、MoeFusedGate、Mrope、RecurrentGatedDeltaRule、Relu、SeparateTableRope、TopKTopPSamplingFromLogits（slot 16）、TopkSigmoid、W4MarlinGemm、W4MarlinParameters、W4MarlinRepack。这里必须保留 Relu/Cast 等当前的保守声明，不能根据常识替源码“补支持”。

53 个公共 key 中，UpsampleBicubic2d 在当前固定配方只有声明、没有物理 provider；这属于不可用，不能计作 false 后的 host replay 成功。64 个物理 provider 不是 64 个公共算子，也不是 legacy/modern view 的物理重复计数。CPU/NVIDIA 的 Add、RMS 私有适配生成器显式校验原 `capture_safe` 方法体不变。

已有证据应分别表述：

- 历史 r9 的 Qwen TP1/TP2 graph 配置，各执行一个八步请求；prefill eager，七次 decode 的 rank 0 公共报告均为一个 device segment、零 host segment、无 fallback。它没有逐 rank 的独立 Graph 节点来源观测，也没有请求 reset 覆盖。其他模型 eager 成功不能补足 Graph 覆盖。
- 历史公共 Add/资源协议、r12 installed legacy/modern RMS 和外部 RMS 示例实际测试过各自的捕获、非空节点、replay、数据更新或重绑边界。这些是限定制品与用例的证据；外部 RMS 的 eager 地址重绑发生在 Graph 外，不能冒充 GraphExec 已自动更新地址。
- 这些历史结果不授予正在构建或计时的新候选资格。没有“64 个 provider 全域捕获通过”报告；不同 provider 分别能捕获，也不能直接推出组合后的 Graph 能捕获。

## 2. 固定 LM 的真实协议

源码锚点和 SHA256 见 `audit.json.source_anchors`，核心入口为 LM `csrc/execution/submit.hpp`、`csrc/execution/graph/graph.cc`、`csrc/runtime/runtime.cc`。

1. **普通提交**：验证 owning Runtime 线程和 tensor device，设置 DeviceGuard，通过 `OpsKey::Call` 执行。RuntimeWorkspaceHandle 提供流有序工作区租约；它的 Clone 有意只保存基础 Handle 字段，避免缓存实例持有 Runtime 回调。
2. **逻辑录制**：先 `OpsKey::Make`，读取工作区大小并分配，再快照 GraphTensor 和标量。RecordedCall 闭包共同持有实例、工作区、Runtime。此时尚未开始 CUDA stream capture，所以构造、权重准备等应在这里或更早完成。
3. **设备捕获**：Runtime 提交内存池 pin lease，Graph 按相邻 `capture_safe` 值分段。在 Runtime 的流上使用 **Relaxed** 模式捕获，逐个调用准备好的实例，再 end/instantiate。捕获期间不执行 host 段。失败会传播并清理，不在被破坏的捕获流上重试成普通执行。
4. **重放**：仍要求原 recording worker；device 段启动已实例化 GraphExec，host 段重新调用 RecordedCall。device 段之后进入 host 段时，旧 LM 明确同步前段流，以允许 host 读取前段结果。这是原协议中有意存在的边界，兼容迁移必须保留；不能另加隐藏 CPU 或设备同步 fallback。
5. **失败与释放**：部分重放抛异常后标记 retired，后续不自动重试；Graph 析构先 drain Runtime 流，再销毁成员，Runtime 和 allocation lease 的声明顺序让它们晚于图和算子释放。异步设备错误仍需在所有者的完成检查处处理，不能把 host launch 返回成功当作设备计算成功。

两个名称容易误解：

- `require_device_graph=true` 只要求最终至少有一个 device segment；允许显式 host 段存在，不是“所有节点必须设备捕获”。整图设备执行验收必须额外检查 `host_segments == 0`、fallback 为空及实际节点。
- `RecordingPolicy::DeviceOnly` 遇到 false，若全局没有要求 device graph，旧实现会记录 `unqualified_capture_operator` 并整体 host replay；全局要求时才拒绝。保留这个既有行为，新接口若提供严格 capture-only，必须是新的显式约定，不能悄悄重定义旧枚举。

此外，环境变量 `INFINICORE_DISABLE_DEVICE_GRAPH_SEGMENTS`、没有构建 Graph runtime、全 host 计划各有独立结果；这些都必须出现在执行报告中，不能把“逻辑 Graph run 返回 0”当作设备 Graph PASS。固定请求采样入口明确禁止在 Graph 录制中调用，因为 request RNG 和 host control views 尚不满足录制协议。

host replay 是主机再次调用原算子接口，NVIDIA 算子仍可向 GPU 提交原 kernel；它不是 CPU 计算回退。报告要分别区分“主机提交 GPU 工作”“设备 Graph 重放”和“CPU 计算”，避免把任何有 host 段的图都误记成 CPU fallback。

## 3. 同一设备 Graph 的最低条件

这里的“同一 Graph”指同一后端的设备 Graph。CUDA 与 NPU 等不同 runtime 不能直接塞进同一个 CUDA Graph；跨硬件由上层框架组织多个设备 Graph 和显式传输、同步依赖。Ops 负责算子/Plan 资格与资源，不再增加一个框架级 Graph executor 或第二套调度器。

同一 CUDA 后端内，应由冷路径预检以下条件，并记录结果和原因：

| 边界 | 需要固定或明确声明的条件 |
|---|---|
| 实现身份 | contract/version、物理 provider/slot、设备与 context、代码/依赖库制品、算法选项；不能因捕获失败改默认实现 |
| 准备状态 | prepare、JIT/module load、算法搜索、设备属性查询、library handle、权重量化/repack、必要 staging 均已完成；有副作用的预热须用隔离状态，不能默默推进 KV/RNG |
| stream/context | 所有 launch/memcpy/library call 使用提交的流；共享 cuBLAS handle 的线程/context 约束不变，不偷偷使用 legacy default stream 或私有未关联流 |
| 工作区 | 容量、alignment、设备、并发独占及租约完整；整个 capture/instantiate/replay/in-flight 完成期存活，不能借用临时 eager lease |
| 状态和输出 | in-place/alias、KV/SSM、RNG、host-visible 副作用明确；capture 应只记录设备工作，重放才推进设备状态；host 计数器不应被误当作每次 replay 的设备状态 |
| 生命周期 | 保留 native Plan、Config/Handle 所需所有权、tensor backing、workspace、external module/JIT code、RT context；GraphExec 销毁和最后一次完成后才可释放，不用 owner cycle 挽留 |
| 并发 | 现有 Plan 非可重入、Gemm worker/context 绑定保持；不同 Graph 的相同 Plan/工作区别名不能并发复用，除非 provider 明确保证并经过测试 |
| 复合 provider | 所有叶子节点与中间资源都符合条件；短路、host 数据依赖、动态子算子选择必须披露，不能仅 AND 一个声明后不检查中间工作区和生命周期 |

CUDA 支持以同一个 capture graph 中的 event 建立跨流依赖，分支必须 join 回起始流后结束捕获；捕获中的流/事件及覆盖它的 device/context 不能同步。Relaxed 也不等于取消这些依赖与执行限制。[CUDA 12.9.1 捕获约束](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#cross-stream-dependencies-and-events)

cuBLAS 大部分例程支持捕获，但 host 输出结果的操作、host/device scalar 模式和内部内存节点有差异。host alpha/beta 会被捕获为值，device scalar 才在 replay 读设备内存；用户工作区可避免特定内部内存节点问题。[cuBLAS Graph 支持](https://docs.nvidia.com/cuda/archive/12.9.1/cublas/index.html#cuda-graphs-support)

当前 Gemm 的 handle 在准备时取得 lease，按 worker/context 管理；执行时设置 stream。不能为了“多流支持”取消其线程检查或并发修改共享 handle。固定 RT 内存池也明确拒绝在 capture 中扩容。当前 W4 Gemm 源码明确写明原 host selector 仍在执行时设置函数属性、查询设备，因此没有捕获承诺。先审计并实测后才能单独提高资格，不能批量把 false 改 true。

## 4. 建议的可实施契约

这是新增接口设计要求，当前尚未实现；旧 `capture_safe()` 原样转发。现代接口可在 **准备好的 Plan** 上增加无执行副作用的能力描述，默认 `unknown/unqualified`，返回原因而不是通过试运行探测：

```
backend + context/device constraints
prepared provider/contract/artifact identity
capture eligibility + reason + tested domain
allowed capture modes / stream topology
workspace and owned-resource requirements
mutable device state / host side effects / RNG protocol
address, shape, attribute and graph-update policy
concurrency / replay ownership
```

声明、预检、运行资格三层分开：声明由 provider 提供；预检检查本次实例和资源；资格证据绑定实际软件栈、机器、dtype/shape/布局和模式。一个 bool 或“某模型 Graph 跑通”都不能替代三层。未知的新硬件保留公共数学契约与未资格状态，不把 CUDA 白名单写回公共 RMS 数学 schema。

需要尤其分清：

- Plan 的地址重绑只影响下一次 host 调用。GraphExec 已保存捕获的地址和 host scalar；若要求既有图改用新的 input/output、workspace、shape/stride、dtype、固定 attrs、Config、provider 或代码制品，默认重新捕获或执行明确支持的更新。普通 eager 重绑本身不会改变旧图；旧绑定和资源仍有效时，旧图可继续按原绑定执行。准备资源或固定属性改变要遵守单独的图租约/失效规则。以后若实现 GraphExec update，必须声明支持范围、检查更新返回值、比较新旧结果；更新失败不能偷偷按新绑定调用旧图。
- 变长 sequence 或 batch 可以先用显式 shape bucket；同 shape 下设备 metadata/内容变化可按实际 kernel 协议支持。不能用“大 buffer 足够”证明任意动态 shape 可复用。
- RNG 要明确 counter/seed/offset 从 host 值冻结还是设备状态读取，每次 replay 如何推进、请求 reset 如何恢复、多个图如何避免复用同一序列。当前 LM 请求采样继续保持录制外执行。
- KV/SSM、量化 scales/zero-points、W4 repack、通信 collective 各有独立状态与顺序。权重格式准备不应在捕获中发生；collective 还要求所有参与 rank 的顺序、版本和图能力一致，单卡 Graph 不授予多卡资格。
- 未来 DSL 的编译缓存、module 生命周期、capture 中的 lazy JIT 和动态 specialization 必须约束；不能把“DSL 最终也是 CUDA”当成已满足要求。

严格 capture-only 的新用法在任何设备提交前完成预检；false/unknown、资源不足或跨后端请求返回明确错误。旧 LM 继续使用原来的逻辑分段和有报告的 host replay。两者都不能捕获失败后自动换 CPU、同步执行或更换 provider 来假装成功。

## 5. 最小真实 A100 验收矩阵

以下保留原 G0 的最小规划矩阵；每项完成状态以独立实测报告为准，本次静态刷新不将其改记 PASS。后续验证使用同一安装 SDK、同一源/依赖指纹，在物理 GPU 1/2 上串行安排；不改变默认 slot 或旧 LM 源码/脚本。

| 用例 | 最低构成及真正要断言的内容 |
|---|---|
| G1 混合来源、单流 | cuBLAS Gemm → native Add → external f32 RMS → 非快速轴 Cat（嵌套 Copy）；prepare 全在 capture 外，同一图非空，多次 replay，更新 captured 地址中的数据，独立 host oracle；记录每步 provider/slot 与实际加载库 hash，零 host 段、零 fallback |
| G2 必需 workspace | 独立 I8 quant/Gemm/dequant 合法链，实际非零工作区；capture 时禁止 allocator callback，持有工作区到最后完成；不足容量在执行前准确拒绝，不通过临时分配补救 |
| G3 条件/非捕获域 | Embedding max_norm 条件两侧；当前 false 的 sampling/W4 作为严格新接口拒绝例；另以原 LM host replay 明确验证 segment/fallback/sync 报告，不能把拒绝算作捕获成功 |
| G4 多流依赖 | 独立已准备实例在 origin/branch 流间 fork/event/join，比较依赖后结果；遗漏 join、错误 context、未关联内部流必须显式失败。LM 的现有单流路径无需因此改变 |
| G5 状态与变更 | 稳定地址重复读取新数据、精确 alias、两个请求 reset；KV 状态逐步比较 eager；更换 host scalar、地址、shape/Config 后必须按契约拒绝或重新捕获，绝不把普通 Plan rebind 当作更新了旧图 |
| G6 生命周期与失败 | 释放 caller view 后保持 backing/Plan/module lease；完成前不回收 workspace；注入 capture/instantiate/执行异常后保留首错、清理 capture、禁止重试部分执行的图；下一独立请求仍可用 |
| G7 原 LM 零改动回归 | 同源重新构建运行 Qwen TP1/TP2 eager/graph，核完整 logits、token、rank0报告；额外通过外部测试 harness 验证 owner-thread、显式 host 分段与失败退休。逐 rank 证据未取得时仍明确写“只观察 rank0” |

每项报告同时保存 compile/run 命令、源码/SDK/依赖 hash、capture mode、device/context、节点数及必要节点类型、segment/fallback、原始输出和比较结果。非空用例必须有实际节点；空 tensor 的零节点是单独边界，不用于证明实际 GPU 工作。只在 capture 前后同步用于测试观测，捕获内部不新增同步。

最小推进顺序：先完成本目录静态清单和术语固定；随后在旧/新安装制品上新增 G1/G2/G3 公共测试；再增加现代 Plan 的可选描述与预检、G4/G5/G6；最后扩充原 LM 和多卡证据。每次连同接入、正反例、文档闭环，不先批改所有 provider 声明。任何失败保留原始证据，本阶段回滚仅撤掉新增 Graph 扩展或测试候选，原 LM、原 bool 和现有 eager/host replay 通路不被替换。
