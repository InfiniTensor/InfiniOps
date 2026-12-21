# 实施状态

本文保留早期阶段记录。当前审核范围与验证结果见[开发基础版](DEVELOPMENT-BASE.md)。

更新日期：2026-11-01。r9已完成固定LM现有能力所需算子接入、全量重编与模型对照；
**尚未取得生产替换资格**。配置/资源/继承/重载协议已修复并实测。
CPU Add初筛不再出现此前确认退化，GPU证据仍不足；正式性能和长稳未通过。
生产仓库和旧SDK未被替换，所有制品保持独立前缀。

## 已完成的实现与证据

| 工作 | 实际结果与边界 |
| --- | --- |
| 单仓库 | 实现、公共契约、兼容迁移与verification同仓；原独立测试checkout已归档 |
| 固定源与依赖 | 五项目提交锁；8个第三方输入、构建环境与工具锁；逐文件校验 |
| 旧产品 | 固定SDK完成；固定LM全部139个生产TU实际编译、严格链接、wheel及隔离加载通过 |
| 接口迁移 | 53类、63正式重载、4种Config；65份公共输入生成桥；执行族恢复跨重载与原生参数行为，39项对象规则对照通过 |
| 实现迁移 | 192份精确源码/构建/许可输入；64条实现：CPU13、NVIDIA51；未搬旧Factory/调度器 |
| 执行核心 | 兼容Call/CanMake/Make/实例进入同一Registry/Plan；不链接旧Ops DSO |
| A100构建 | SM80、ABI0、Release；Flash局部参数、Marlin私有C++20、linked sampling保持 |
| 算子功能 | r9完整CUDA实编188任务，23/23 CTest通过；含Attention、采样、I8/W4、MoE、状态、Graph及正反例 |
| 同源对照 | 四个GPU测试程序在旧SDK实际通过；源码hash与候选一致，原不支持路径验证拒绝 |
| SDK安装 | 新前缀、新Ops清单+固定RT/CCL清单精确组装，ELF依赖及相对搜索路径审计通过 |
| LM接入r9 | 原LM源码/构建脚本零修改，139/139生产TU实际重编、缓存命中0、链接、wheel、隔离加载通过 |
| 模型对照r9 | 36成功配置、4原拒绝全部同源对照；496份完整logits、48个token-only值、16份Eagle真实target hidden逐位一致 |
| 目录边界 | 25目录全部分类；24至少一种合法机制实际执行；Kimi3在固定LM中无条件拒绝SiTU，保留原错误 |
| 扩展整链r17 | 40/40命令通过：安装消费、单文件out-of-tree、三文件Mul、外部契约+helper、删除重配、OFF残留标记 |
| 资源/配置r9 | 资源11项、跨重载39项、配置CPU9/GPU6、能力查询50项均通过；无公开契约内部辅助类继承回归通过 |
| 独立安装r9 | Add CPU/GPU各164项、12dtype；配置15项及能力50项直接链接安装SDK通过，60段Add设备指令与旧/r7逐字相同 |
| 生命周期 | Clone切片/allocator、owning元数据、地址重绑、typed config、动态RNG、碰撞、重入/异常/active clear回归通过 |
| 恢复制品 | 完整旧SDK及wheel保存，隔离解包逐文件一致并实际加载；不是生产服务切换演练 |

UpsampleBicubic2d在固定旧配方仅有公共声明，无可执行实现，继续保留原拒绝行为。
RowL2Normalize保持CPU加载用途，不引入隐式GPU→CPU回退。实现数量不是支持域证明。

Qwen结果严格限定一个本地权重集、一条prompt、每配置一个8步请求及四组配置；
未执行跨请求reset。权重内容已hash冻结，上游revision未确认。各小型机制配置使用
确定性非零权重、原loader/finalizer和两次会话/reset，不等同于公开完整模型质量。
Graph观测来自rank0公开报告，不外推为逐rank全面跟踪。三个循环模型配置只有token
证据，没有logits。W4加载后参数字节未核验，视觉/VideoNSA/Eagle范围分别受限，
见[逐目录覆盖审计](LM-COVERAGE.md)；不代表全形状、全分支或完整服务验收。

## 性能初筛与未完成门槛

固定Add64源码、相同工具链、单线程及CPU亲和性，10对交替新旧测量：

| 候选 | CPU Call配对median | CPU准备实例配对median | 结果 |
| --- | --- | --- | --- |
| r1 | 约1.468×旧版 | 约1.729×旧版 | 明确退化，禁止交付 |
| r2（借用Args、无分配匹配） | 约1.139×旧版 | 约1.368×旧版 | 仍明确退化，禁止交付 |
| r3（SSO、native Handle复用、限定执行） | 约1.107×旧版 | 约1.311×旧版 | 仍明确退化，禁止交付 |
| r4（执行族、原NVCC前端） | 约1.111×旧版 | 约1.340×旧版 | 仍明确退化，禁止交付 |
| r5（准备时缓存执行族及预算） | 约1.072×旧版 | 约1.100×旧版 | 仍明确退化，禁止交付 |
| r7（完整资源协议、最终安装包） | 约1.065×旧版 | 约1.163×旧版 | 仍明确退化，禁止交付 |
| r8（完整产品Add私有执行视图） | 约1.002×旧版，区间跨1 | 约1.049×旧版 | prepared仍明确退化，禁止交付 |
| r9（完整配置/继承协议修复） | 约0.924×旧版 | 约0.953×旧版 | CPU十对均更快；GPU证据不足，未放行 |

表中点值是十对比值的中位数；所引95%区间是配对log-ratio几何均值的bootstrap区间。
r9 CPU prepared对应的几何均值为0.949845，与中位数0.952920分别记录。

r3已移除元数据重复heap分配和native Handle重复Clone。r5进一步在准备时缓存执行族
和预算、一次验证对象族类型、避免热调用重复RTTI和缓存身份引用计数。
缓存仍完整比较准备元数据；现代typed路径保持严格校验，旧对象执行按下节的原生协议。
历史候选GPU提交有变慢信号，不能按初筛未触发大退化标志宣布通过，新制品必须重新测量。

这是问题定位初筛，不是正式A/A三会话、30配对及多重比较验收。初筛无退化也不能取代
正式门槛；旧r1–r8制品、失败测量和日志冻结保留。

Add执行ABI受控实验复用r7核心/桥，借用执行视图相对同构控制组CPU Call约快9%、
prepared约快11%。实际r7与两实验的60段CUDA Add指令字节相同。最小DSO本身有
约2–3%的CPU差异，不能推断完整产品已修复；只允许在下一全量候选限定Add适配，
再做直接旧/新配对。实验不是性能资格，也不能批量推广到全部实现。

r8随后实际完成全量154任务、19/19 CTest与独立安装CPU/GPU各164项矩阵。
旧SDK/r7/r8的60段Add设备指令逐字相同。直接旧/新测量如表：CPU prepared
10/10更慢，GPU prepared提交配对约+0.43%且区间下界高于1，均不得放行。
r8没有再次重编LM；配置修复后的r9已统一完成139TU和36+4模型复验。

r9 CPU Call/prepared的配对区间分别为[0.91584,0.93381]、[0.94011,0.95934]。
GPU各区间跨1，Call批量提交上界1.02957、prepared同步上界1.07165，仍不能排除
超过1%的退化。没有删除尖峰或用CPU收益抵消GPU不确定性；正式性能资格仍为false。

## 准备实例协议缺口（独立旧/新同源实测）

旧Add允许Make(alpha=1)后执行alpha=2，RmsNorm允许live epsilon，Gemm存在live alpha、
条件transpose及原本忽略beta的行为。r3把全部标量当准备常量，会误拒绝这些调用。
相反，CPU Fill原本就拒绝value变化，不能把所有标量统一放开。

旧Add/RmsNorm/Gemm还允许同一实例full→short调用：Add使用1.0，而后两者回到原实例
保存的准备值；r3按准备重载类型dynamic_cast，会误拒绝。r5已通过类型化执行族复用
唯一native实例修复，不统一补默认值、不重新prepare或换provider。未资格provider仍
只允许原严格同重载执行，新typed接口的严格契约不变。原native也并非都有完整检查。

八类多重载算子24个有方向的旧行为矩阵已实际比较：13允许、7原生拒绝、4构造不支持
（未执行）。连同12个基础规则和3个参数变体，共39项规则在旧SDK与r9全部通过。
原生异常要求类型/文本一致、拒绝前无输出改写并可恢复；r4的4处构造文本差异保留失败证据。

固定LM当前submit保存同一参数tuple，首批模型没有触发这些缺口；这不构成忽略公共
接口差异的理由。新的实例回归和对应最终制品模型/性能复验都必须实际执行。

另一次独立同源实测发现set_handle与stream/workspace在旧接口中独立：仅set_handle
不能改变无Handle调用的stream。r5错误地同步了它们，r7已修复并通过实际Graph
节点1/0/1、poison/replay验证。原资源检查、空租约、Clone所有权及替换次序不能被
统一Context语义覆盖。对应11项GPU/资源/错误文本测试在旧SDK和r9通过。

## 配置协议修复与扩展边界

同源旧/新实测确认：旧CanMake不Clone配置，Make在构造完成后Clone一次；r7却
提前Clone且Make共两次，可能改变派生Clone返回不同精度配置时的选择结果。
旧实例set_config立即原子替换实际native配置，throw保旧、null清空；新wrapper
只更新自己，未传native，导致GEMM setFullFp32被忽略、旧owner延迟释放。

固定LM未直接调用该setter，但它属于受保护的公共对象协议，不能以模型已通过
忽略。r9已同时覆盖选择/构造借用边界、唯一Clone及slot、setter所有权、
未知派生配置生命周期和旧Call缓存投影；严格typed Plan不持有悬空或可变属性。
原失败证据保留，同源旧版15项和r9安装后15项均通过。内部Conv1d辅助类的无公开
执行族继承问题也已修复，不创建虚假的公共契约；源r19失败和r20成功分别保存。

supports及配置能力查询必须纯且幂等。当前选择与Registry校验仍会重复查询，
不承诺非幂等自定义回调的调用次数与旧一致；冷路径性能尚待正式测量。普通provider
不自动获得pinned旧配置投影资格，含ordinary候选的混合AUTO域也不授此资格。

## 未完成的门槛

- 完整模型/分支矩阵：各目录剩余配置分支、公开真实MoE/循环/量化/视觉模型、
  多页边界、批量、长上下文、TP4/8与PP、服务状态/KV/RNG对照；循环模型全logits。
- 正式A/A及A/B、全部算子准备/首次/热调用、模型/服务性能、内存与尾延迟。
- 旧24小时/新72小时长稳、故障注入和完整服务恢复演练。
- 通用现代契约前端仍限CPU f32二元规则；复杂LM兼容输入尚未收敛为最终语义契约。
- CMake已按职责分模块；核心/兼容/native尚在同一共享库target聚合，最终内部组件target拆分未完整。
- LM模式通用外部GPU包、DSL AOT、正式组合provider、新简洁接口等价能力与Python。
- 1000–2000契约规模、历史契约不可变校验；国产平台逐一实机资格。

不将缺项记为完成或跳过。S0和S4/S5整体门槛仍未关闭；本轮完成S2必需实现迁入和
固定LM现有能力的安装/全编译/模型对照闭环，不能据此宣布全部阶段完成。

## 证据入口

- verification/baseline/a100-sdk-build-result.json：旧SDK及依赖锁。
- verification/baseline/lm-legacy-native-build-result.json、lm-candidate-native-build-result.json：全量LM构建。
- verification/baseline/a100-candidate-sdk-assembly.json：首候选安装来源。
- verification/baseline/lm-candidate-model-result.json：四组模型逐位比较。
- verification/baseline/lm-candidate-r7-functional-result.json：最终r7完整构建、七组模型及64份logits对照。
- verification/baseline/lm-candidate-r9-functional-result.json：最终r9完整构建、36成功配置/4拒绝及所有数据身份。
- verification/baseline/lm-native-resource-protocol-old-result.json：旧SDK同源资源协议基线。
- verification/baseline/a100-task-recovery-result.json：完整旧制品保存与隔离恢复。
- verification/evidence/sdk-extension-a100-26-r17/README.md：40条扩展验证及生命周期探针。
- verification/evidence/call-performance-screen-r1/：首候选退化证据。
- verification/evidence/call-performance-screen-r7/README.md：最终r7直接旧/新性能阻断证据。
- verification/evidence/call-performance-screen-r8/README.md：完整产品Add适配、安装和直接旧/新性能。
- verification/evidence/call-performance-screen-r9/README.md：最终r9安装、配置/继承修复及性能初筛。
- docs/LM-COVERAGE.md：25目录与模型/输入/状态/量化/视觉限制的逐项审计。
- verification/experiments/add_execution_abi/README.md：受控执行参数实验及迁移边界。
- docs/ARCHITECTURE-REVIEW.md：保留历史发现，按时间追加修复和限制。
