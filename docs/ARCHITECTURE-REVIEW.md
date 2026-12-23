# 独立架构验收审核

> 第1–10节保留2026-10-31早期快照及历史发现。当前实施已经迁入完整固定LM配方；
> 请同时阅读第11节和STATUS.md，不能将早期“缺52个入口”作为当前状态，亦不能
> 因接口迁入而推定完整替换资格已取得。

审查日期：2026-10-31。审查者：稳定性与验收智能体。范围：新增算子、out-of-tree
源码实现、共享测试、运行时对象协议以及真实 LM 接入的前置条件。

**结论：已经证明受限 CPU Add 的安装消费和单文件源码扩展；完整架构验收尚未
通过，不能将该结果提升为 LM 替换资格。** 本轮主线程及其他智能体正在修复
契约/包发现和 Handle Clone 兼容问题；代码出现修改不等于修复已经验证。

## 1. 审查快照与证据边界

- 仓库 HEAD：`85c44b5cb23b4588413135d669c249edd44af034`。
- 本轮读取工作树时间：2026-10-30 20:01:46 UTC，即北京时间 2026-10-31 04:01:46。
- 工作树包含并发实施中的未提交修改。第 8 节记录逐文件读取时的 SHA256；它是
  审查定位记录，不是假称一次原子、已通过测试的源码快照。
- 已读取实际证据：[Linux SDK r3 报告](https://github.com/InfiniTensor/InfiniOps/blob/75a1c81ac842dbf095f73ee391a5d644a2889520/verification/evidence/2026-10-31/linux-foundation-r3/sdk-integration.json)
  与 [Linux foundation r3 报告](https://github.com/InfiniTensor/InfiniOps/blob/75a1c81ac842dbf095f73ee391a5d644a2889520/verification/evidence/2026-10-31/linux-foundation-r3/foundation-report.json)。
  SDK 报告明确限定 `S1 CPU float32 Add only; not LM replacement`。
- r3 记录 4 个基础正例、8 个扩展正例、外部包仅 `add_reverse.cc`、核心修改数 0。
  公共套件另有每 provider 两个非法 alpha 负例。这里的 8 不包括这些负例。
- 当前 `src/legacy.cc`、`tools/generate_contracts.py`、`tests/test_runtime.cc` 的 hash
  已不同于 r3 报告，不能沿用 r3 的 PASS 为本轮修改背书。`tests/add_suite.h` 的
  hash 与 r3 一致。
- 本次审查未重新执行编译、GPU、LM 或性能测试，仅核对源码和已有真实报告。

本文件随单仓库迁移使用 `verification/` 保存证据。仓库合并本身不改变已验证
范围；安装消费测试仍需独立 build/安装前缀，不能通过源码树里的私有头补齐 SDK。

## 2. 状态判定

| 状态 | 含义 |
| --- | --- |
| 通过 | 指定范围有真实执行证据；仅适用于报告中的源码/产物指纹，不自动覆盖本轮新修改 |
| 部分 | 已有实现或局部执行证据，但关键语义、平台或失败路径尚未验证 |
| 未实现 | 所需执行路径尚不存在，或只有设计/生成片段而无完整接入闭环 |
| 阻塞 | 当前缺口阻止相应架构阶段或 LM 晋级；不表示整个项目无法继续开发 |

二进制插件、热卸载和跨工具链通用 ABI 按首版架构明确排除，不记作“已通过”，
也不作为首版阻塞。首版 out-of-tree 的含义是源码 SDK 接入及构建时聚合，允许
重新编译/链接宿主；不得描述为向现成 DSO 动态注入实现。

## 3. 通过：已有真实执行的受限路径

| 编号 | 验收项 | 已有证据与限定范围 | 后续仍须满足 |
| --- | --- | --- | --- |
| A01 | 安装 Consumer/Provider SDK | r3 从安装前缀编译消费者，使用真实固定 InfiniRT TensorView；只覆盖 CPU float32 Add | 本轮修改后以新源码/安装物指纹重新运行；消费者不得依赖源码私有头或原 build 目录 |
| A02 | 已有契约新增单文件实现 | 外部包只包含一个 `.cc`；先使用安装 Provider SDK 编译，再重编聚合宿主；核心/契约/公共套件零修改 | 自动发现增删、两个 build 目录、无变化增量和生成物丢失恢复仍需补测；不能由此宣称支持全新契约或新依赖机制 |
| A03 | 同契约两个 CPU provider 共用套件 | 内置与 reverse Add 均执行固定独立答案，含广播、stride、空输出、输入和输出 padding 保护；不是把一个 provider 的答案当另一个的 oracle | 本轮改动后重跑；新增“非默认实现故意算错”的反向验证，证明套件会阻止发布 |
| A04 | 旧默认/slot 不被新实现抢占 | Add 默认仍为 `builtin.cpu.add.f32`，旧 active index 为 `{0}`；显式 provider 选择有运行测试 | 每个后续旧算子迁移都要对照原默认、slot 及 CanMake 行为，不能从 Add 推导全部兼容 |

## 4. 部分：存在实现但证据不足

| 编号 | 验收项 | 源码事实或缺口 | 哪个真实测试通过后才能晋级 |
| --- | --- | --- | --- |
| A05 | 公共声明与 provider 分离 | Add JSON 生成类型、默认属性与 hash；provider 引用契约。审查时 `CMakeLists.txt` 仍固定 Add，原 `src/registry.cc` 固定 Add 默认；本轮已开始改成装配默认，但新路径尚无通过报告 | 安装 SDK 后，不修改中央 CMake/registry/总头/测试入口，自动发现第二个契约并实际执行；重建时契约 hash 和接口同步；新包不能覆盖既有契约或默认 |
| A06 | 契约、重载和类型检查 | 原生成器只支持 CPU float32、binary broadcast、三个 Tensor 和一个 double；本轮扩展到零/一个属性及 catalog 校验仍在实施。不能等同于完整 LM schema | 实编合法重载；拒绝重复 ID/版本/重载、同名生成符号冲突、错误嵌套字段、非有限默认值、C++ 保留词、错误 provider 签名；至少再覆盖可选 Tensor、多输出及真实 typed Config 之一 |
| A07 | 共享测试基础设施 | Add 套件有独立 golden、输入保护与 NaN 失败；runner 仍依赖固定函数和 `shared_cases=4/8` 文本检查 | 每次调用输出 `(contract, overload, provider, device, case_id, outcome)`，对照冻结必测清单；故意让非默认 provider 算错/写输入/返回 NaN 必须整体失败；零套件、少 provider、必测 skip 均失败 |
| A08 | Plan 基本协议 | CPU 已测无地址准备、重新绑定地址、shape/stride/attrs 不可漂移、显式 workspace 优先、缺 workspace 拒绝、执行后失败不重试；Plan 默认不可重入 | 测 Plan 持有 provider/准备资源的真实所有权、Registry 销毁后的约定行为、不同 Plan 多线程；实际 A100 非默认 stream、capture/replay、异步错误与资源延迟释放。先明确析构/同步规则，再验证 kernel 未结束时资源不被复用 |
| A09 | 语义属性和旧配置 | Add alpha 与元数据进入 Plan，变更被拒绝。`legacy_policy` 对 `requires_config_aware_provider()` 直接拒绝；不是已支持 typed Config | Gemm FullFp32、TopkSoftmax 属性、Attention 的 logical_kv_upper_bound 等分别从旧 Config 转到新准备语义；差异配置必须产生正确选择/准备结果，不能只保留 implementation_index |
| A10 | 即时 Call 与执行开销 | `Operator<Add>::Call` 进入 functional；functional 每次 prepare 后 call。prepare 与 run 都做契约校验和 supports；目前未见旧 Call 对等的准备缓存实现 | 按真实旧调用方式记录 prepare 次数、分配次数及 host/device 时序，比较首次/热 Call 和显式复用 Plan；完整配置作 key、相等比较不只看 hash，必要时测试同地址更新输入。无缓存不自动等于性能回归，但没有 A/A、A/B 证据不能宣称等价 |

重复校验可能是明确的安全边界，也可能形成热调用成本；应根据真实执行测量和
允许重绑定的属性划分验证阶段，不能为了通过微基准直接删除必要校验。

## 5. 未实现：必须增加真实纵向样例

| 编号 | 验收项 | 当前状态 | 必须执行的闭环与关键负例 |
| --- | --- | --- | --- |
| A11 | 三份内容新增公共算子 | 尚无完整通过证据；本轮其他智能体正在实现包/契约/套件发现 | 在已建立的外部包中只新增“声明＋实现＋公共用例”，如同规则域的 ScaledSub；自动生成、装配、安装、调用，不能修改中央入口。统计一次性包 manifest 与每算子文件，不能隐藏一次性工程成本。删除契约/实现后不得保留旧注册或假通过 |
| A12 | 同契约不同平台 | 生成器和公共校验仍限定 CPU；两个 CPU 算法不证明多平台 | 同一公共契约下 CPU 与真实 A100 provider，声明并验证各自支持域，共用适用语义 case；GPU 输入错选 CPU、错误 device/stream、未支持 dtype 在执行前失败，禁止隐式 CPU 搬运或回退 |
| A13 | 量化准备与执行 | 尚无 PreparedWeight、旧 W4 三类入口的完整实现/安装验收 | 从实际 AWQ/GPTQ 参数与原打包布局完成准备/repack/Gemm；检查格式、group size、零点、scale、dtype、device、provider 和版本身份。跨 provider/device 的 PreparedWeight 必须拒绝；权重原地改变不能误用旧缓存 |
| A14 | 第三方库实现接入 | 源码 Add 样例未覆盖依赖库、handle、descriptor 和 workspace | 安装 SDK 外接一个真实库实现，记录实际库来源和版本；非默认 stream 正确，缺库/符号/错误配方失败，资源释放正确；不把一份能编译的包装头算成库接入通过 |
| A15 | DSL AOT | 架构要求存在，当前无完整实现 | 先 RMSNorm，再有状态 recurrent Gated Delta；从 DSL 源生成安装产物，在无 DSL 编译器的离线运行环境调用。缺产物、错误架构、陈旧缓存失败，不能临时 JIT、调用旧库或要求 LM 初始化编译器；状态多步、重置和请求隔离实测 |
| A16 | 组合 provider | 当前无组合计划及专项测试 | 先 fused-add/RMSNorm 分解，再 Attention 分解；prepare 阶段确定全部子节点、支持域、资源及精度。循环依赖必须拒绝；后续节点不支持时前面节点不能先写入；中途失败不 fallback；检查 workspace 重叠、别名、多输出和状态 |

新硬件/依赖、复杂多源 kernel、量化格式和状态执行域不适用无条件“一文件”
承诺。先完成一次性平台/包机制，才检验该环境内普通新增实现的文件数。

## 6. 阻塞：当前不能提升为完整架构或 LM 资格

| 编号 | 阻塞项 | 已确认事实与本轮状态 | 解除条件 |
| --- | --- | --- | --- |
| B01 | Handle Clone 切片兼容缺口 | HEAD 的 `context_from_handle` 从 `handle.Clone()` 的对象调用 allocator；固定 LM `csrc/execution/submit.hpp` 的 Clone 故意返回基础 Handle，仅保留提交字段，因此派生 workspace 回调会丢失。原测试 Clone 返回派生类型，未覆盖真实 LM 形状。本轮工作树已改为从原提交 Handle 借用 allocator，但尚未附新运行证据 | 用与固定 LM 一致的“Clone 切片、原 Handle 有 allocator”类型及非零 workspace kernel 实测；确认调用原 allocator，显式 workspace 优先，短租约/异常正确，实例 `run` 不偷偷分配；同步借用边界和 GPU stream-ordered 释放另有专项验证 |
| B02 | 新算子/包闭环未证明 | A05/A11 的 Add 硬编码和中央默认正在修复；部分文件改成生成式装配不代表安装链已经通 | 新的 fresh-build 报告实际完成三文件算子、公共套件自动发现、安装消费、坏 provider 失败及无中央手改；指纹必须对应本轮新源码 |
| B03 | A100 生命周期与语义配置未验收 | CPU Add 不能验证 GPU 异步、Graph、typed Config、KV/RNG/recurrent、量化准备 | 至少完成 A08/A09/A12 的真实 A100 纵向样例，再迁移相关算子族；未验证的执行域不扩大支持声明 |
| B04 | 完整 LM 尚未接入 | 当前只有受限 Add 兼容切片，剩余接口、对象协议、支持域及全部生产配方没有通过证明；静态清单和 profile 的 API-only 条目不能算执行覆盖 | 固定原 LM 源码/脚本/业务配置不改，重新编译和打包后运行；完整必需支持域零缺失、零意外 skip，严格禁止旧 Ops DSO/旧调度回退，允许搬入并重建的旧 kernel |
| B05 | 功能/性能/长稳/恢复资格缺失 | 统计门禁单测、SDK 构建和安装消费均不是真实模型或性能证据 | 独立 oracle、同前缀 logits/状态、完整模型三层验证；冻结 A/A 后 A/B 无已确认退化；完成所承诺单/多卡矩阵、24h/72h 测试与整套旧制品恢复演练。证据不确定不能当通过 |

B01 的修复不得把原 Handle 的借用上下文缓存到超出提交生命周期的位置；也不能
要求 LM 改写原 Clone 行为来适应新库。执行后失败可能已经写入输出或更新状态，
禁止在同一脏状态上自动换 provider 重试。

## 7. 后续执行顺序与统一报告要求

1. 完成并复核 B01/B02：CPU 安装链、单文件扩展、三份内容新算子、套件发现及
   明确的失败样例；每项连同接入、测试、文档一起交付。
2. 完成真实 A100 上的同契约多 provider、Plan/stream/workspace/Graph 生命周期及
   语义配置；明确每个执行域的支持和拒绝行为。
3. 库调用、量化、DSL AOT、组合 provider 分别完成至少一个真实纵向样例，补充
   对应公共套件与专项测试；不能仅复制 Add 骨架。
4. 在上述机制已验证的基础上迁移 LM 所需实现，逐项保留原支持域，随后完成
   固定 LM 全量集成、性能、长稳及恢复。旧环境基线采集可并行，资格不能提前。

报告必须保存源码/契约/套件/工具链/依赖/安装物指纹、实际 provider、设备和 case
身份、通过/失败/声明不支持/未验证的分类、实际执行数与跳过数。预先冻结的必测
清单决定通过范围，不能用本次恰好发现的文件或 provider 总数自己定义分母。

审查时 CTest 的 `sdk_evidence_boundaries` 与 `sdk_verification_boundaries` 执行
同一 `test_verify_sdk.py`。重复执行不能计作新增能力覆盖；后续报告按独立测试
身份统计。新增输出文本、测试数量上升或重命名阶段均不能自动改变本文件状态。

## 8. 审查时文件指纹

以下清单在 2026-10-30 20:01:46 UTC 读取。规范化文件 hash 映射的 SHA256 为
`7bfe9472dff75e01c32c674b985077b28011a4ac18dd0fb8b701d69849f1b557`。

| 文件 | SHA256 |
| --- | --- |
| `CMakeLists.txt` | `28b61afb3c1c383b8bf358707878a0eb3d88262c59b23b47a0429d2b02eb82dd` |
| `tools/generate_contracts.py` | `629970fa8b2aef36a72cdf8f9c953dd06f81996f9c6b814b5ac295d4fcfa12c7` |
| `tools/assemble_providers.py` | `648a21e022e13c05e7103d49eb992639e881450da285228838a6c9c93d1fabd6` |
| `tools/verify_sdk.py` | `0cc4d5a9c177a3f3d0dcc13ff81bfe785efd4c990303268851590ba3a63c7b7d` |
| `include/infini/ops/provider_sdk.h` | `a81dd2bbc367c8a1b3df954aaa40322b63fbde815bb8cfc4faea83734ac5e1fb` |
| `include/infini/ops/legacy.h` | `8da90348d5e2aba4610876c7caf657b065a24d7084c9acacd060376415e218c6` |
| `src/legacy.cc` | `779c356c383db5f6a67ad5a0e10b55ad92be8b317603a986a1cb134c4247283a` |
| `src/registry.cc` | `bf04e1eb8fe02842491c19dfd4a7cf64e6da0d83bcbbd5dd69b5d6ffecb39b7a` |
| `tests/test_runtime.cc` | `d53a6337c2d6cd6e82ea6e8cb98ed6b4be4d5d89173fbdba5879ca6fd00794d2` |
| `tests/test_codegen.py` | `b3c51b19a3e218994326d48bf3f36c1c0fea4c88f3ec3a6739c2fb76263f3946` |
| `tests/add_suite.h` | `244f481a3edde11eb8ffa8eb8ba6e99ea0c048cef7348596c298511a16b9267f` |
| `docs/ARCHITECTURE.md` | `419f24340385c944c90bd715c955fb52ac5fd322445893a4123a61911129fa4b` |

## 9. 本轮后续验证记录（由主线程补齐）

本节预留结果，不预填 PASS。状态更新必须关联新源码和真实执行报告；原审核内容
保留为时间点记录，修复后在此说明哪些编号解除，哪些限制仍存在。

| 项目 | 新源码/产物指纹 | 命令与实际报告路径 | 结果及状态变化 |
| --- | --- | --- | --- |
| B01 Clone 切片兼容与 allocator 生命周期 | r6报告source_sha256记录逐文件hash | [SDK实编](https://github.com/InfiniTensor/InfiniOps/blob/75a1c81ac842dbf095f73ee391a5d644a2889520/verification/evidence/unified-a100-26-r6/sdk-integration.json) | 同步CPU切片/非零workspace回归通过；GPU异步生命周期仍未验证 |
| B02 外部包发现、三份内容新增算子、公共套件自动接入 | 同上；与当前核心源码逐字复核一致 | 同上37条真实命令 | 受限二元规则三文件接Mul、外部新契约+helper、删除重配、安装消费通过；不是任意schema验证 |
| A01–A04 本轮安装消费/单文件实现/默认映射回归 | r6安装与源指纹 | [foundation](https://github.com/InfiniTensor/InfiniOps/blob/75a1c81ac842dbf095f73ee391a5d644a2889520/verification/evidence/unified-a100-26-r6/foundation-report.json) | CPU回归通过；完整legacy/多硬件仍不完整 |
| 坏实现、缺套件、重复身份等实际失败样例 | 工具/源码包对应r6 | [故障注入](https://github.com/InfiniTensor/InfiniOps/blob/75a1c81ac842dbf095f73ee391a5d644a2889520/verification/evidence/unified-a100-26-r6/adversarial.json)及代码生成单测 | 控制组及非默认错值/NaN/输入修改真实实编验证通过；缺suite/重复身份/关键词由生成器负例覆盖 |
| 单仓库 verification 迁移后的统一入口与证据路径 | 无嵌套.git；历史checkout已归档 | [CTest](https://github.com/InfiniTensor/InfiniOps/blob/75a1c81ac842dbf095f73ee391a5d644a2889520/verification/evidence/unified-a100-26-r6/ctest.log) | 78个验收工具单测、16个SDK Python单测、5个CTest通过；不重复计成GPU/模型覆盖 |
| Linux ELF内部符号抢占 | r6公开global_registry导出保持，内部assembly/defaults/anchor不导出 | [符号审计](https://github.com/InfiniTensor/InfiniOps/blob/75a1c81ac842dbf095f73ee391a5d644a2889520/verification/evidence/unified-a100-26-r6/symbol-audit.json)；[原失败](https://github.com/InfiniTensor/InfiniOps/blob/75a1c81ac842dbf095f73ee391a5d644a2889520/verification/evidence/elf-r5-mixed-repro/report.json) | 安装消费者custom→global functional→custom混用回归通过；未全局隐藏RTTI |
| B04 固定LM真实编译 | 安装Ops/RT DSO及头指纹见报告 | [LM审计](https://github.com/InfiniTensor/InfiniOps/blob/75a1c81ac842dbf095f73ee391a5d644a2889520/verification/evidence/unified-a100-26-r6/lm-audit/report.json) | NOT_COMPATIBLE：Add submit 0；53/4引用清单1（52op+3typedConfig缺失）；原copy.cc 1；坏语法负控正确拒绝 |

最终源码包SHA256为`5a8975a76494bfe99dae798a8006df91cca3801794ec20cb03a67d953afab73b`。
本轮新增了LM实际打包要求的许可证目录安装与字节检查，但完整LM链接/wheel仍未通过。
原LM、第三方依赖及安装SDK前后均未改动，详见LM审计的完整性字段。

## 10. 扩大支持域前仍需关闭的设计项

- 同版本契约的历史不可变校验尚未实现。当前hash可以拒绝同一次构建中的provider
  与声明不匹配，但不能代替对已接受catalog的历史比较；必须验证同版本修改默认值、
  shape/精度语义会被拒绝，兼容演进按版本政策执行。
- 1000–2000契约规模未验证。CMake目前逐文件向生成器传递命令行参数，大目录还需
  文件清单输入、分片生成和真实大规模构建测试，不能沿用早期实验结果自动宣称通过。
- 现有schema仅验证二元广播，不能推导已经支持同名多重载、optional/list/多输出、
  bool/枚举属性或复杂继承协议；这些正是迁移真实LM的Copy和typed Config所需工作。
- Legacy Add当前的CPU/float32/disjoint子域仍比旧Add窄。LM源码模板编译通过，不能
  表示in-place、其他dtype、返回式调用或GPU执行已经兼容。
- 跨设备默认策略尚未验证：当前默认按契约选择，CPU provider的支持判定仍依赖
  公共CPU规则。扩展到GPU前，必须补每个provider的独立device能力与按平台选择，
  防止放宽公共device域后把GPU Tensor交给CPU实现。
- 本轮发现Linux ELF内部组装函数可被外部消费者同名符号抢占，r5实测混用失败。
  内部符号隔离及custom/global混用回归进入r6；公开SDK导出及RTTI不作全局隐藏。

## 11. 2026-11-01固定LM完整接入及性能复审

三个独立专家分别负责公共接口/插件、稳定性/验收和构建/实机接入。迁移与试验代码
均在当前单仓库；verification保持安装后黑盒消费边界。原生产checkout和旧SDK不变。

### 已实际关闭或推进的缺口

- B01/B02：r12扩展验证40条实际命令通过，安装消费、三文件新契约、外部provider、
  helper TU及删除重配完整执行。借用Args不被Plan保存，元数据和Config独立拥有；
  运行supports、重入、异常恢复、active clear有独立C++探针。限CPU二元扩展域。
- B03：完整CPU13/NVIDIA51原实现条目迁入；Attention/采样/I8/W4/MoE/循环状态及
  GPU Graph基础fixture实际执行。原生源码和编译输入由192文件hash锁保护。
- B04编译/打包：53类63正式重载生成桥；139/139原LM生产TU零修改编译、严格链接、
  wheel和隔离加载通过。新SDK的RT/CCL/SAM/TVM与旧版相同，Ops来自新构建，无旧DSO回退。
- B04代表执行：Qwen3-14B TP1/TP2×eager/Graph四组各8步，32份完整logits逐位相同；
  仅rank0有Graph公开观测。不代表所有模型/并行/状态/服务矩阵已通过。
- 构建闭环：独立原SDK可重建；完整旧SDK压缩包和wheel已保存，隔离解包逐文件一致并加载。

证据参见verification/baseline中的SDK/LM构建、模型对照与恢复报告，以及
verification/evidence/sdk-extension-a100-26-r12/。原失败报告和r6证据不覆盖重写。

### 架构判断和未解决的边界

当前兼容路径已经满足“公共声明与实现分离、唯一Registry/Plan、稳定旧slot、
Call和Make共用选择、不回调旧调度器”。准备实例按类型执行，不逐次字符串查找。
导入原核和厂商调用不等于导入旧调度系统，源码清单/配置增量负例对此作了实际检查。

固定头文件迁移前端支持复杂重载、optional/list、多输出和typed Config，但它是
过渡兼容输入。现代JSON语义契约仍限二元规则，旧头不可长期当成最终语义规范。
普通三文件证明也仍限该规则，不能扩大为任意GPU/DSL/状态算子。最终契约收敛、
LM模式外部GPU包、DSL AOT、组合provider及Python仍需单独闭环。

### 性能阻断

r1在相同Add64新旧配对中存在明确固定host开销；r2借用Args及无分配metadata匹配
减少开销后，CPU Call仍约+13.9%、准备实例约+36.8%。GPU提交有小幅变慢信号。
当前禁止交付。后续候选继续消除缓存的6次shape/stride vector分配和重复native Handle
Clone，不能删除逐次元数据、supports、workspace校验来换取表面性能。

这些10对初筛用于定位问题，没有正式A/A基线和完整多重比较性能资格。原r1模型结果
不能自动用于修复后的DSO；最终制品仍须重构LM、重新模型对照，再完成正式性能和长稳。
B05保持阻断，不能将目前可执行视为最终可替换。

## 12. 2026-11-01对象协议修复与最终r7复验

后续独立旧/新同源检查发现两类真实差异，已完成修复，而不是调整测试去容忍差异。

1. 准备/执行重载不是同一个域。旧Add允许live alpha且full→short回到1.0；
   RmsNorm/Gemm的short执行使用实例保存值；Fill在不同平台的动态value行为不同。
   r3曾错误冻结全部参数及重载。生成执行族复用同一个原生实例，CanMake仍只判断
   构造能力，不作为跨重载执行判断。39项旧规则矩阵在原SDK与r7通过；r4的精确
   异常文本失败证据仍保存。未获迁移资格的provider继续使用严格同重载路径。
2. 旧Handle快照与stream/workspace字段独立，set_handle不应同步后两者。
   r5曾破坏无Handle调用的stream，导致Graph捕获节点数改变。r7按原字段与Clone
   生命周期绑定；同源11项原/新测试涵盖Graph节点1/0/1、poison/replay、I8
   4,194,560字节workspace及短/空/错位/别名拒绝和恢复，全部通过。

这些差异表明“使用了统一Context”不能代替兼容对象协议。新增InvocationState与
类型化执行族属于唯一Plan的兼容执行绑定，不做重新选择、重复prepare、第二套
缓存或失败换实现。现代typed路径仍执行完整预算和元数据校验。

r7实际完成16/16 CTest、原LM 139 TU全量重编（缓存命中0）、原构建脚本打包及
隔离加载。该制品上的Qwen四组32份、MoE16份、Mamba16份完整logits与旧版逐位
一致；GatedDelta两会话16个token一致，但没有完整logits证据。证据与制品身份见
`verification/baseline/lm-candidate-r7-functional-result.json`。这些小型用例和一个
本地公开模型权重集不能自动证明25个模型目录、量化模型、视觉、多卡/服务全矩阵。

最终r7的直接新旧Add64配对仍显示CPU Call约+6.5%、prepared约+16.3%，两项
10/10对更慢；GPU批量host提交亦有额外开销。调查阈值不是允许退化的额度。
功能结果没有解除B05，原生产SDK没有被替换。

独立Add执行ABI实验只改变provider私有的执行参数视图：prepare继续拥有全部
元数据，execute同步借用，原数学体和设备kernel不变；六次正确性运行通过。
复核1183份证据hash和实际r7/control/borrowed三组各60段设备指令，字节一致。
相对同构控制组CPU约快9–11%，GPU提交约快2–3%。最小DSO也有2–3%CPU差异，
所以只同意在另一个完整候选限定Add适配，再做全量旧/新对照。实验不是r7修复，
不得据此批量改写64个provider或宣布性能通过。

## 13. r9固定现有能力闭环与最终独立审核

最终源为r20归档 `a8628dcccc9b120750aa79556da3a931d8564d6ef6d213992dfc1c9d8b27b96d`，
安装Ops为 `50017bee6384d3c82c545ecb128539ff98f6972ce1bea9d4280542d64baea822`。
原192个native与65个公共输入保持精确字节，原生产checkout和旧SDK未切换。

### 本轮实际完成

- 23/23 CTest；独立安装Add CPU/GPU各164、配置CPU9/GPU6、支持域50通过。
  配置的选择零Clone、构造后唯一Clone、setter即时所有权、旧投影缓存及strict隔离
  闭环。卷积内部Conv1d继承触发的无执行族编译错误已按PlanState边界修复，新增
  无公开契约辅助类回归；r19失败及r20成功均保留。
- 原LM源码/构建脚本零修改，139个生产TU实际编译、缓存命中0、严格链接、wheel
  和源码外隔离加载。RT/CCL/sampling/TVM字节不变，新Ops实际来自r9产物。
- 36个成功配置和4个原拒绝完成同源对照：496份完整logits、48个token-only值、
  16份Eagle真实target hidden逐字节一致。25目录全部分类，24至少一种有效机制
  执行；Kimi3固定源码本身无条件抛SiTU错误，保留该拒绝而不改变激活来冒充支持。
- 独立稳定性智能体直接重验原始tar、wheel native payload、139条编译命令及实际
  `.npy`数据，并从fixture model_type重新映射25目录；没有仅采纳构建智能体的汇总。
  SDK证据722份payload逐hash相符，old/r7/r9的180个设备段逐字节复核一致。

模型原始大包含1655份payload与1份manifest。结果及全部身份见
`verification/baseline/lm-candidate-r9-functional-result.json`，逐目录界限见
`docs/LM-COVERAGE.md`。Qwen仅每配置一个8步请求，reset属于小型用例；W4 CPU
post-load字节、循环模型全logits、完整视觉/视频与speculative调度不计为通过。

### 性能与保留边界

r9 Add64直接旧/新十对：CPU Call/prepared配对中位比约0.924/0.953，几何均值比约
0.92425/0.94984；两项十对均更快。
GPU区间均跨1，部分上界大于1%分辨率；prepared逐次同步上界1.07165，仍是证据
不足。不能宣称正式无回退或用CPU收益抵消GPU不确定性。本轮保持核心冻结，没有
再混入移除虚调用、改变所有权或删除校验的优化。

最后接口/插件专家未发现固定64实现及受保护LM调用域的新阻断，保留一项查询
边界：选择与Registry校验仍会重复查询supports；接入契约要求能力查询纯且幂等，
不承诺非幂等自定义回调的调用次数与旧一致。普通新provider不自动获得pinned
资格，混合AUTO域、opaque属性、legacy setter后strict拒绝均明确区分。若后续消除
重复查询，应使用同一核心的已验证选择证据，另作协议和冷路径性能验收。

本轮完成固定LM现有能力所需的实现迁入与安装/全编/模型对照；B05及正式S4/S5
仍未解除。长上下文、多卡/PP完整矩阵、服务/KV/RNG状态、性能、长稳与恢复门槛
依然适用。不得把本节或任何局部通过替代最终架构和发布验收。
