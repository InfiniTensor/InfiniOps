# 旧接口复用离线调优结果

同一份 InfiniLM 源码通过原构建脚本重编。调用方继续使用 DefaultConfig、Call、CanMake、Make 和算子对象。产品默认关闭此实验功能。旧接口覆盖与可替换实现的范围分别管理。当前试验涉及 NVIDIA 的归一化、融合归一化和循环状态，沐曦和海光的归一化与融合归一化，寒武纪的融合归一化及昇腾的门控激活。具体资格取决于构建配方、语义映射及实测结果。未覆盖的调用保留原配方。参见[统一选择的目标与现状](UNIFIED-SELECTION.md)。仅启用构建选项不会自动生成调优表。

## InfiniTensor 旧接口

固定 InfiniTensor 配方保留原 ABI、实现槽位和框架源码。沿用原有的生成式 Legacy 构建，
启用 `INFINIOPS_ENABLE_TUNING`，并选择提供调优候选的实现包。无需开启 LM 兼容选项。
构建时只复用与本产品类名、旧头文件摘要和重载签名完全匹配的语义映射。
缺少映射、契约未选中、需要另一个产品的私有转换或候选不支持本次输入时，继续使用原实现。
例如，旧 dispatch 接受的 `Config{}` 或带有产品默认意图的配置可参与选择。
显式设置槽位 0 或 8 的调用保留原选择及拒绝行为。固定框架中已有的显式调用不会因挂载表而改变。
仍要求显式槽位的旧包装类可能在 `DefaultConfig(device)` 中直接终止进程，不能用它代替
`Config{}` 测试。本次接入也不改变这些旧包装类的行为。

查看安装目录的 `share/InfiniOps/projections.json`。其中 `generated` 表示能把该重载转换成统一契约，
实际命中需在对应框架入口检查 `selected` 记录。若裁剪掉共享映射或没有选择任何调优契约，
此配方不会生成投影报告。映射变化会更新该配方的部署标识，需重新生成调优表。

## 单机部署

开启 `INFINIOPS_ENABLE_TUNING` 后，可直接使用安装目录的 `share/InfiniOps/tools/tuning/deploy.py`。
普通实现树上的 `VARIANT` 自动参加即时调用的候选筛选。已生成语义映射且保留原实现的 Legacy `Call` 和 `Make` 也能筛选这些候选。
显式指定 provider 或数字槽位（包括 0）始终优先。`Config{}` 只有在解析结果与产品默认槽位一致时才允许调优。
保留计划的替换需要通过重绑约束。零工作区或捕获要求不满足时，在提交前保留默认路径。

```sh
python "$tool" tune --dir "$deployment" -- ./benchmark
python "$tool" run --dir "$deployment" -- ./application
python "$tool" clear --dir "$deployment"
```

benchmark 在最后一行打印 JSON，例如 `{"result":"output-checked","elapsed_ns":31234}`。
每次都应校验全部输出，失败时退出非零。result 取确定的校验摘要。
elapsed_ns 用同步完成的真实业务窗口。即时调用包含准备，重复使用计划的稳态窗口单独测，
图重放计时应覆盖实际更新与重放。调优工具通过独立进程验证命中，再针对每个键做 ABBA，
最后复验组合结果并做一次独立 ABBA，仅安装更快的决策。不要把短测当作正式性能保证。
每次只调一台机器、一种设备环境和一种模式。图资格使用 `--mode graph`，调优与运行使用同一选项。
默认目录为用户缓存目录下的 infiniops。更换工具链、设备、配置或模型配方后清空并重新调优，
已经启动的进程需要重启。校验值由启动工具读取本地表后生成，仅用于检查读取一致性。
缓存目录由部署所有者维护。手工管理受信任的外部表仍可使用下文接口。

## 框架透明使用

部署方以真实运行窗口选出决策后，可把合格表编入 SDK。应用照常启动，不需要认识表文件、
提供回调或在设备上试跑其他实现。第一次部署、未见过的输入或不满足资格的候选继续使用产品默认。
已有 Plan 和设备图保留绑定，换表后重启并重新准备。清缓存只移除外置表；
撤销内嵌选择可在启动前设置 `INFINIOPS_TUNING_PROFILE=off` 或重新构建不带表的 SDK。

调优键区分每个张量的 dtype、形状和步长，精度选项也必须进入契约属性。
不同 dtype 组合分别取证。举例来说，Square 的连续 FP32 路径可以获选，同形状 FP64 仍交给通用实现。
有限候选和实测样本只支持在已测范围内选优，不能保证任意新工作负载全局最优。

## 使用方法

调优构建要求 CMake 3.19 或更高版本。以下示例以 NVIDIA 为例，在原有固定 SDK 的 CMake 参数基础上添加选项。保留原 ABI、RT、工具链和第三方依赖锁。默认使用静态 OpenSSL Crypto。已有配方也可通过 `INFINIOPS_TUNING_CRYPTO_LIBRARY` 显式提供绝对库路径，使用动态库时需验证实际加载的依赖。

```sh
-DINFINIOPS_ENABLE_LEGACY=ON -DINFINIOPS_ENABLE_LM_COMPAT=ON \
-DINFINIOPS_ENABLE_NVIDIA=ON -DINFINIOPS_LM_USE_MIGRATED_PROVIDERS=ON \
-DINFINIOPS_ENABLE_TUNING=ON -DINFINIOPS_TUNING_DEPLOYMENT="$RELEASE_ID"
```

1. 在目标设备上运行正常业务入口。仅在单独的采集进程设置 `INFINIOPS_TUNING_DIAGNOSTIC=1`，保存 stderr。每条 observed 表示一次准备，selected 表示已选定替代计划，其中 reused 表示复用了空闲计划。它们都不统计 Graph 回放次数。记录不包含张量内容。
2. 使用安装目录 share/InfiniOps/tools/tuning 下的离线工具。用 legacy_table.observations 读取同一部署的记录。调用 legacy_search.select(observed, candidates, measure, confirmations=3, max_ratio=0.99)。candidates 按 provider ID 提供一组完整的十六进制键。measure(table_bytes, provider_id, phase) 是由调用方提供的独立测试进程适配器。
   - verify 阶段用临时表逐项比对真实执行结果和显式固定基准，检查负例并返回实际 selected 的键到 ID 的映射。路由有缺项或不一致时终止。
   - measure 阶段关闭诊断，调用 search.h 的交替测量，返回每个键的 Trial。比值按候选耗时除以固定基准耗时计算。首次搜索和独立复测分开。适配器负责完成同步和输入状态隔离，失败不得报告为胜者。冷启动、热 Call、保留对象和图回放不能混用计时口径。
   - 按复测中位比值择优。未过门槛的键不写入。没有胜者时保留原配方，无需生成表。工具不会自行执行未知算子的试跑，也不会在业务请求中做搜索。
3. 用 legacy_table.encode(observed, winners) 输出二进制表，或用 `python3 legacy_table.py discovery.trace winners.json promoted.iot` 封装已确认的键到 ID 映射。命令输出表的 SHA256。外置部署从受信的发布清单传入该值。
4. 生产可将审核后的文件通过 `-DINFINIOPS_TUNING_EMBED=/absolute/path/promoted.iot` 编入原 libinfiniops.so，重新安装 SDK 和打包框架。无需改变启动参数。外置表可在启动前设置 `INFINIOPS_TUNING_PROFILE=/absolute/path/promoted.iot` 和 `INFINIOPS_TUNING_SHA256=<digest>` 覆盖内嵌表。设置 `INFINIOPS_TUNING_PROFILE=off` 后重启进程可恢复固定选择。外置表无效时保留固定选择。运行期间不热更新。

## 何时可以选择其他实现

- Config 复制和 Clone 保留默认意图。手动设置任何数字槽位，包括同号默认值，都视为显式固定。缓存键区分这两种来源。显式 Automatic 沿用旧行为。CanMake 和旧对象的创建仍由原配方决定。
- 仅在通过原有准入后，允许具有已审查的手写或生成映射的实现于创建对象或 Call 缓存缺失时查询一次。加速卡的目标身份由平台提供。CPU 的 `native`、指针位宽和 `local` 不能区分主机，只能在单机部署内复用。共享家目录时请为每台机器指定独立的 `--dir`，换机后清空重测或更换 `INFINIOPS_TUNING_DEPLOYMENT`。构建标记纳入发布 ID、provider 清单、RT 哈希、ABI 和编译器版本。其他影响执行的依赖、编译选项或计时策略变化时，发布方必须更换 RELEASE_ID。
- 完整键包含契约身份、元数据、属性和相对别名关系。使用 selection-v2 后须从同一制品重新采集，旧表不再命中。I 表示即时调用，C 表示缓存调用，M 表示显式持有。小写 i、c 和 m 用于不要求捕获的调用。两类捕获要求暂不能合装为一张表。旧 Make 没有图模式参数，普通持有对象和捕获前准备共用 M。部署若混用两者，应同时复测，无法确认收益时不发布该键。当前只允许零工作区、计划自身不持有可变业务状态、可重绑的候选。原路径可捕获时，候选也必须可捕获。原对象的捕获标志仍然有效，候选的能力不能改变原路径。
- 候选来自所选包的 `INFINIOPS_TUNING_IDS` 或上述普通 `VARIANT`，通过类型化 Registry 资格检查后保留 Plan。自动选到其他实现时，保存原注册项的资格检查。每次重绑都要同时满足原实现和候选的约束，不能只看形状。执行检查元数据、属性及绑定，变更 Config 后禁用旧选择。未覆盖的输入在提交前沿用原实现。资格声明与实际 Plan 冲突时报告错误。开始执行后不切换、不重试。图回放不读表。
- 新增实现时由平台包提供候选、设备识别和资格。旧签名到契约的映射属于兼容适配器，需覆盖所有重载、可变配置、资源和别名语义。兼容目录使用已有映射自动生成投影，产品配方只选择需要的实现包和契约。选择器与离线表无需识别模型、厂商或算子名称。

## 已接入的边界

- Call 沿用旧对象缓存。Make 每次构造新的对象，同一对象的重复执行复用已准备的计划。只有通过 `INFINIOPS_RECYCLABLE_PLAN_IDS` 声明不持有地址、异步资源和可变状态的候选才允许在对象释放后，按线程及契约复用空闲计划。两个活跃的 Make 独占各自计划。图仍持有的计划不会进入空闲池。旧对象本身的准备成本仍存在。
- 归一化使用旧对象固定的 epsilon 和真实权重绑定。原位融合的两个输出都需要检验。旧接口可省略的参数若不符合候选约束，仍使用原实现。
- 循环状态必须由调用方显式传入。只试选无索引且提供最终状态的调用。带索引时旧实现对无效槽清零，候选可能保留旧值，因而整类排除。执行时不读回索引来判断数据内容。
- 构建外置实现、确认显式选择不被覆盖、按调用生命周期测量的方法见[安装后样例](../examples/offline_selection/README.md)。单算子胜者不一定出现在模型负载中，模型需另采实际键，并在同一制品上开关表复测。

## 选择与缓存的兼容边界

- 显式指定 provider 时，仍只准备指定实现。自动选择要求原默认实现和候选都接受本次输入。仅元数据相同不足以证明实际地址合法。
- 对地址对齐等重绑条件更严格的实现，包作者应使用 `Registry::add_binding_limited`。它可用于显式选择、单次调用，以及保留原实现的旧接口投影。长期持有的普通 Plan 不自动缩小重绑域。提交后发生错误直接向上传递。
- 已使用声明式后备策略的包按显式设备默认、显式全局默认、设备后备值的顺序处理。已有冻结配方保留原默认槽位。新增实现不能自行改变受保护的默认路径。
- 调优表身份会随提供者来源锁、解析出的默认策略、规则头和调优编码变化。升级前保留原版完整 SDK 及其表，新版按新的 `deployment.txt` 重新采集和生成。不要修改旧表的身份字段来复用它。
- `sdk::ScopedPlanCacheRetirement` 给指定 Registry、当前线程上的缓存调用点设置数量软上限。仅在未命中时检查。确认回调返回 true 表示该契约的旧对象允许重建，所有异步提交已完成，且没有图再使用它们。回调必须由了解执行生命周期的资源所有者提供。示例见 [缓存测试](../tests/test_device_defaults.cc)。
- 无确认、仍有在途资源或回调拒绝时，继续接收新输入并保留已有对象。此时没有硬数量或显存上限。调用方需在停用缓存或销毁运行环境前排空工作。普通 Legacy 调用沿用此前的持有行为。
