# InfiniOps 初期推理替换计划（历史文档）

当前模块边界见[库架构](LIBRARY-ARCHITECTURE.md)。算子开发请从[接入规范](ADDING-OPERATORS.md)开始。以下保留初期目标供核对。

版本：2.4.0；日期：2026-11-01；状态：实施中，尚未取得 LM 替换资格。

本文件落实用户批准的《InfiniOps 首版验证算子库实施计划》，取代旧工作区文档
以原仓库内增量重构为主的实施路线。历史分析保留为参考；实验 README、局部代码
和测试报告不能覆盖本文件。构建和复测方法见 [开发基础版](DEVELOPMENT-BASE.md)。

## 1. 固定目标

在独立 InfiniOps-next 仓库建设最终架构，以 InfiniLM 推理作为首个完整验证产品。
公共语义用例放在 suites，测试基建放在 testing，回归入口放在 tests 和 legacy/tests。
实机归档、原始日志、性能数据和部署决策留在仓外。原 InfiniOps 保持现有生产能力。

首版硬件为 8×A100 40GB。允许更换安装前缀及重新编译/打包 LM；LM 源码、构建
脚本和业务配置不改。首版不承诺已编译旧 LM 的二进制 ABI。替代范围包括固定 LM
在旧 A100 SDK 上已有的全部能力，不允许缩减到一个成功模型。

固定版本：

| 项目 | 提交 |
| --- | --- |
| LM | 1b005e15ad3a0f965935a645d46f3b69abe12314 |
| Core | 2b4f2f20584a69b074f62a455e3de7368e3446c2 |
| Ops | 1ca4777610d77e9063fffdb975ab35da8466104d |
| RT | cd1d48258f0a6b8d9f66111d5d6cb1664205e78d |
| CCL | 51cc9db31d58aac21643d72f0f77cf5c9ecfaee5 |

不得混入算法优化、默认实现切换、精度变更或 RT/CCL 升级。训练、Autograd、
热卸载及跨工具链通用二进制插件不在首版范围。首版源码插件构建时静态聚合。

## 2. 组件与执行链

`旧接口兼容桥 / 新类型化接口 → 唯一 Registry → Prepare → Plan → Provider → RT`。

公共契约独立于实现，具有稳定算子/重载标识、版本、参数/默认值、输出、shape/
dtype/layout/stride、别名/写入/状态及精度要求；复杂规则使用版本化纯函数。
契约生成接口、兼容桥和测试元数据。旧头快照只用于验证；不维护两份独立权威声明。

Provider 提供支持判定、准备、资源需求和执行。支持判定不得执行计算或更新状态。
Registry 初始化后冻结。Plan 固定 provider 与准备资源，执行只绑定动态地址及上下文。
缓存键包含完整配置、设备、重载、provider 和必要元数据；完整值比较，不仅比较 hash。
动态 KV 内容和临时地址不能错误成为准备常量。执行失败不自动换实现重跑。

准备重载与对象执行重载分开建模。固定旧接口允许同一实例调用同 Key 的另一正式
重载，其默认值可能来自原构造状态；不能统一补默认值或为执行重新准备。兼容层
通过生成的类型化执行族绑定同一个 Plan 内的原生实例，保留其 live 参数、忽略参数
及原生拒绝行为。该绑定只授予经固定 manifest 审核的迁移实现，不参与注册/选择/缓存，
不暴露裸实现指针。Plan检查族类型与准备设备，执行族检查结构，异常不重试。

CanMake是构造能力查询，不是已准备实例另一重载的执行查询。不能把构造支持判定
直接套到执行上；原生实现也并非都有完整检查。未获资格的provider同重载仍走严格
Plan::run，跨重载拒绝；新类型化接口保持完整元数据/attrs/supports校验。即时Call
缓存键仍比较完整准备参数，不能因为实例参数可动态变化就删掉这些缓存字段。

旧对象资源协议也不能与新Context协议混为一谈：`set_handle`只克隆快照，不同步独立
stream/workspace字段；无Handle实例调用按这些字段执行。克隆可具有不同字段、动态
类型和资源所有权，必须保留替换、异常与销毁次序。兼容提交使用类型化InvocationState
同步转移唯一快照，不把调用方或临时state指针保存在计划里。

旧Call的显式workspace优先、空租约回到原生判断、成功租约两次Clone及提交期租约
存活均保持；不能额外加入会拒绝旧合法调用的通用workspace判定。LegacyObject状态
由固定原实现执行原workspace检查，CanonicalContext及现代typed路径仍按计划预算
严格检查。旧Call失败保留已选对象但绝不自动重试；现代typed缓存保留其原失效策略。
这些差异属于显式兼容策略，不产生第二套选择器、缓存或调度器。

配置也区分选择、构造和执行：旧CanMake/选择不调用virtual Clone；选定原生对象
构造完成后恰好Clone一次并写入实际slot。实例set_config只在Clone成功后立即转移
唯一所有权，throw保旧、null清空，不重新选择或prepare。构造期读取的Topk/KV属性
继续保持构造值，执行期读取的GEMM精度则按原实现生效，不能统一动态重应用属性。

同步选择作用域可以借用原Config，拷贝或移动到持久对象时必须立即脱离借用。
已知类型保存非virtual值快照；无法无副作用复制的未知派生对象使用明确opaque
legacy属性，只有受审的旧执行绑定可以执行，strict Plan不得假装拥有完整快照。
普通新provider和新typed路径仍拥有完整不可变属性；legacy配置更新之后也不得让
同一计划的strict入口用陈旧属性检查已变化的native对象。原生配置只保留一份owner，
不延长旧Clone寿命来满足另一个属性副本。

固定旧路由的Call配置键使用审查过的每Key语义投影，覆盖原slot、GEMM精度、KV
容量、Topk配置及Mul/RowL2浮点位模式；仍由唯一核心缓存完整比较参数与投影值，
不保留旧scalar-hash-only相等规则。普通provider保留完整已知配置键，未知配置不
自动缓存。只读路由资格可以按冻结Registry身份记忆，不能以名称前缀授予资格，
该记忆不保存Plan、不选择provider、不执行算子，也不是另一套调用缓存。

迁移实现可以在私有执行入口使用借用视图，准备阶段仍必须拥有完整元数据和资源。
借用只限同步主机提交，不能保存临时视图、容器或调用方引用；异步设备执行只能使用
生命周期合格的数据和设备元数据。对固定原实现的类型/形参适配必须有输入hash、
有界变换和生成审计，保持计算体、精度、设备kernel及默认路由；不能用通用文本
改写器未经审核批量迁移。首个限定对象为Add，仍使用原provider ID与slot，构建时
只选择一个具体类型。原始输入不可改写，实际旧/新功能、设备指令及性能另行复验。

显式 Context 提供 device、stream、workspace 服务；KV、recurrent、RNG 状态显式绑定。
不引入隐式全局执行环境。普通调用为 typed functional，复杂调用支持显式准备复用。

内部按契约生成、核心、兼容、平台、provider、安装导出拆分 CMake target，全部生成物
在 build。LM 发行仍为聚合 libinfiniops.so，保留原安装头、CMake target、许可证和
既有 sampling.so/libtvm_ffi.so 依赖。不得新增 LM 原打包器无法携带的必需 DSO。

## 3. 兼容边界与接口退出

必须保留原公共签名、默认值、返回/显式 out、配置类型、安装布局、错误行为、
实现索引与默认路由。Call、CanMake、Make、实例调用、Handle 继承/Clone/workspace
租约、capture_safe 及实例生命周期均属于 LM 接入协议。

兼容 CanMake 结果不得因新 provider 自动扩大，否则会改变 LM 分支与性能。
旧索引显式映射到稳定 provider ID，不根据注册顺序编号。

| 当前形式 | 保留的语义 | 新入口及退出方向 |
| --- | --- | --- |
| Call | 立即提交与准备缓存 | 生成的 functional |
| Make/实例 | 稳定资源、重复执行、Graph | prepare/Plan |
| DefaultConfig/数字索引 | 原默认和显式选择 | 发布配方/稳定 provider ID |
| typed Config | 属性、精度、准备容量 | Attrs/Policy/Constraints |
| Flash 长参数与空占位 | Attention、KV更新、长度、mask/window/LSE | 类型化描述及缓存视图 |
| W4 Marlin 三类入口 | AWQ/GPTQ打包、重排和执行 | prepare_weight/PreparedWeight/quantized_linear |
| Operator/Factory | 旧 LM 类型和链接协议 | 仅兼容层，接入方使用SDK |

Gemm FullFp32、TopkSoftmax语义属性和logical_kv_upper_bound不能丢失或只保留索引。
旧 KV、W4 物理布局继续接受；provider 专用 PreparedWeight 不能直接跨 provider 使用。
采样 seed/offset、random_value 映射和 top-k/top-p 顺序保持。

首版不修改 LM 使用新接口、不发默认弃用告警。后续单独迁移调用方，重新验收后才
讨论移除入口或独立兼容包；不按日期自动退役。

## 4. 内核、插件、DSL 与组合

搬入固定源码内核、厂商调用及必要辅助代码，保留来源、许可证和编译选项。
依赖旧基类的元数据准备迁入新 provider；禁止链接旧 Ops DSO、回调旧调度器或保留
第二套完整注册/调度。允许复用旧算法，不把复用描述为重新实现所有 kernel。

源码包独立 manifest 配置一次后自动发现实现、生成注册和链接引用。已有契约及充分
测试时普通实现新增一个文件；新算子通常为声明、实现、公共用例三份内容。
多源kernel、新依赖/硬件成本如实记录，不隐藏到“单文件”承诺。

DSL 构建期 AOT，运行不要求 LM 初始化 Python 编译器；先 RMSNorm，再有状态 recurrent
Gated Delta。独立验收，不修改生产默认。组合 provider 至少验证融合归一化分解与
Attention分解；执行前检查完整支持域/资源/循环，禁止副作用后重试、隐式CPU/跨设备/
精度降级。功能覆盖与生产性能替代资格分别报告。

## 5. 阶段门槛

| 阶段 | 内容 | 完成门槛 |
| --- | --- | --- |
| S0 | 固定源、旧SDK/LM、调用清单、A100 A/A基线及恢复包 | 旧产物可重建/运行/恢复，无未分类能力 |
| S1 | 新仓库、契约生成、核心、对象协议、外部消费 | 普通算子完整走新核心且可安装 |
| S2 | 全部LM依赖分批迁移 | 每批声明/实现/兼容/测试/安装/性能闭环；原LM全量构建 |
| S3 | 外部包、新契约、DSL、组合及新接口 | 无核心手改接入，公共测试复用，旧库依赖为零 |
| S4 | A100全部矩阵、性能、状态、长稳 | 零必测缺失/意外skip/确认退化 |
| S5 | 新旧SDK、LM wheel、完整报告及恢复演练 | LM零改动替换，恢复实际成功 |

迁移顺序：基础搬运/索引/逐元素 → GEMM/Embedding/Norm/激活/RoPE/采样 → KV/Attention/
Graph → I8/W4准备与执行 → MoE → CausalConv/Mamba/Gated Delta → 多模态及剩余调用。
早期完整模型可运行即接入 LM，不等所有算子搬完才首次集成。

A100保持SM80、ABI0、Release、CPU/NVIDIA、linked sampling；无Torch和运行时Triton
JIT。Flash/Marlin固定归档和patch；C++20仅Marlin局部，不提高LM公共C++17要求。
实际驱动/CUDA/GCC/NCCL及全部制品hash在旧基线测试前冻结，新旧共享同版本RT/CCL。

## 6. 验收矩阵

独立参考算子 + 同前缀逐步logits/状态 + 完整模型/服务三层验证。新旧独立拥有KV/
RNG/workspace和可变输入。确定性同路径逐位一致，其余先冻结既有精度契约或旧版
非确定性范围，禁止根据候选结果放宽容差；整数/索引/布局/状态精确检查。

真实模型默认Qwen3-0.6B、Qwen3-30B-A3B、Qwen3-Next-80B-A3B-Instruct、mamba-130m-hf、
Qwen3-VL-2B-Instruct、Qwen2.5-7B-Instruct-AWQ/GPTQ-Int4；固定权重/tokenizer revision/hash。
I8制作固定LM接受的可复现compressed-tensors小型检查点。所有模型目录都有有效的小型
结构权重及分支用例，保留合法head/group/shard/packing；小型用例不代称真实模型。
旧版不支持的模型明确记录，机制用有效结构用例覆盖；旧版应支持但运行失败不得删用例。

batch=1/3/8及旧容量边界；序列=1/17/128/512/2048/8192及可运行长上下文边界；
decode=1/128及小模型长状态；KV边界=B±1、B、2B±1、2B；所有原dtype、stride、alias、
可选与非法参数；Graph/host replay、paged/static、并发/复用/取消（按原支持）。
旧支持的TP1/2/4/8、PP2/4和≤8卡组合均有合法用例；不支持组合验证拒绝行为。
候选测试前冻结矩阵，不能因失败删减规模或并发。

严格替换：LM tracked源码/脚本hash不变，源码外安装消费/LM wheel成功，实际库和
provider来源可验证；移除必需provider必须失败；诊断覆盖Call和Make/execute，正式
性能关闭逐调用trace。声明、链接、import、API-only均不是执行覆盖证据。

## 7. 性能、长期与恢复

指标分别判：准备/首次/热调用、加载/量化准备、TTFT、prefill、decode、吞吐、
p50/p95/p99、峰值/稳定/长期内存及多卡重叠。不能互相抵消。

同机同软件/权重/请求/时钟策略交替配对，A/A≥30独立配对跨≥3会话；查看A/B前冻结
族、分辨率和样本量。稳定指标分辨率上限1%，cold/p99为2%，不是允许损失预算。
配对log-ratio、同时95%区间及多重比较校正；已确认退化任何幅度均失败，无法排除
超过分辨率的退化为不确定。噪声大改善实验，不放宽门槛。p99每版本每正式场景
≥10000请求，请求不能伪装独立运行；新增拷贝/同步/泄漏有因果证据也阻断。

旧基线≥24h，新版≥72h混合长稳。隔离环境注入缺依赖/OOM/provider失败/rank退出/
进程异常。恢复停止接收、排空或终止、重启完整旧制品；KV/RNG/Plan/Graph不复用。
在途请求明确失败，由上层按旧约定处理，不自动重放已部分输出的请求。

## 8. 交付及跨平台

完整交付：新SDK和零改LM wheel；依赖锁/旧恢复包；契约/兼容审计；独立测试一键
入口；每能力四态记录；外部包/新算子/DSL/组合样例；全部人工文件变更统计；版本
架构、状态、评审与验证证据。实际报告缺失时禁止标记首版完成。

国产平台复用契约/核心/兼容/测试，从原Ops迁入对应kernel、平台公共组件和库适配，
建立独立工具链配方；核对RT/CCL、精度、Graph、量化布局和厂商库后执行同一验收。
A100通过不推导其他平台通过。任何阶段不把未验收的新库替换进生产。

## 9. 规范修订记录

- 2.4.0：根据原SDK同源数值/所有权实测，固定Config选择借用、构造后唯一Clone、
  setter即时转移、构造/执行属性区别、opaque legacy与strict隔离及受审缓存投影。
  不改变原LM代码、默认算法、精度、唯一执行核心或验收门槛。
- 2.3.1：限定迁移实现私有的prepare拥有/execute借用视图边界、输入与有界派生审计；
  首个对象Add，公共ABI、原数学体、设备kernel、默认provider/slot与验收门槛不变。
- 2.3.0：根据同源Graph与资源实测，固定Handle快照与执行字段的独立语义、唯一快照
  所有权、workspace租约/Clone顺序、失败保留策略及状态验证责任。新增规则不放宽现代
  typed路径，不改变原实现、默认选择或精度。
- 2.2.0：根据旧/新SDK同源实测，将准备重载与旧对象执行族明确分离。修正全标量
  固定和跨重载dynamic_cast误拒绝的设计缺口；保留唯一Registry/Plan、完整缓存键、
  旧native实例及现代严格契约。不改变零修改LM、无回退、单仓库与全部验收门槛。
