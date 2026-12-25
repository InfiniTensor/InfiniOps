# 实验性自动选型与离线测量

## 即时调用的在线选择

普通实现树内使用 `INFINIOPS_IMPLEMENTATION(CANDIDATE, Impl)` 的实现参与选择。参考
[CUDA 向量加法](../providers/nvidia/cuda/ops/arithmetic/add/packed.cu)。
调用方照常使用 `functional::add` 或 `functional::add_args`。显式 ID、部署选择器、固定产品目录及组合算子沿用原策略。
已准备的 Plan 在其生命周期内保持原绑定。通过 `INFINIOPS_ONLINE=0` 在进程启动前禁用采样。

- 仅允许已验证且可互换的无副作用实现。实现必须检查设备、布局、地址对齐和类型。随机、带外部状态、原地修改和有额外别名要求的实现不要声明为候选。
- 按线程、注册表代次、契约、设备序号、张量元数据、低八位地址和属性隔离结果。每个契约最多缓存 32 项。前四次走默认实现。在设备上再用一次真实请求预热候选，避免把模块加载成本计入稳态比较。
- 每个键顺序检查至多八个候选，最多比较其中两个符合条件的实现。事件按键独立，慢流不阻塞其他形状的选型。对每个候选按 ABBA 和 BAAB 在连续的可采样请求上比较。A 为原默认，B 为候选。
  候选计分包含设备事件耗时和额外的流状态、契约与替换资格检查耗时，排除查询事件本身的开销。两轮都快过 2% 才有机会采用。每个请求只执行一次，执行出错直接向调用方报告。
- CPU 使用稳态时钟。设备要求 RT 具备事件计时和捕获状态查询，且显式流未在捕获。只轮询上一笔事件，未完成时继续使用默认实现。
  不主动同步，不回放输入。每线程最多采样 128 次，累计提交耗时达到 20 ms 后停止新增测量。该软预算不包含设备排队和全部资格检查。
- 通过 `benchmarks/portable` 的 `check_online` 目标检查选择逻辑。无参数运行计数测试。设备测试用 `check_online <设备序号> <偶数边长> <算子名>`，边长最大 2048。分别设置 `INFINIOPS_ONLINE=0` 和 `1`，比较同一台设备上的结果。非零 `online_dispatches` 表示候选曾执行，不能证明它最终胜出。

| 平台 | 算子名 | 候选适用条件 |
| --- | --- | --- |
| NVIDIA、沐曦、海光 | `add`、`mul`、`silu` | 稠密、同形状、满足向量地址对齐和长度约束的 FP32 张量，各实现另行检查属性 |
| 上述三端、寒武纪、昇腾 | `fill` | 稠密、非空、正零值、InfiniRT 设备与流匹配 |

`fill` 使用调用方的流提交 InfiniRT `MemsetAsync`。负零、非零和有填充的布局沿用类型化实现，执行失败直接上报。海光通过 HIP 确认流归属，并由 InfiniRT 核对活动设备。其他平台使用 InfiniRT 上下文查询。候选不保存张量地址，不创建流，不申请临时内存。

## 离线选择

旧接口可通过[离线调优桥](LEGACY-TUNING.md)使用已验证的结果。

## 接入一个实现

1. 沿用现有 Contract 和 Provider SDK。在宿主自己的 Registry 上注册基准和候选。用 `freeze_with_candidates({id1, id2})` 代替 `freeze()`，使候选不参与唯一默认实现推断。显式的产品默认仍然有效。使用已冻结的全局 Registry 时无法事后加入实现。
2. 在目标 worker 创建后，按实际环境构造 `DeviceTarget`。把 SDK、依赖、精度、允许的实现制品和测量协议版本写入 deployment 身份。使用 `MeasurementProfile::scope` 区分每次准备、保留计划、含准备的固定调用窗口、图首次构建和图稳态回放。配合 `deployment_id` 调用 `add_for_target` 时只提交一个通过复测的胜者。
3. [安装工具](../tools/generate_tuning_codec.py)从已规范化的契约生成 `workload_key`。IOT1 的键只覆盖契约、设备、Metadata 和 Attrs。使用方验证制品完整性、来源和全部重绑域。别名或地址对齐可能影响资格时，不能仅凭同形状采用决定。拒绝导入缺少本地类型化对照的键，不修改运行中的旧表。
4. 通过 `SnapshotPublication` 发布并在进入请求时构造 [SelectionSession](../include/infini/ops/experimental/session.h)。宿主持有 Registry 和目标上下文，保证绑定在请求内有效。传入的 drain 回调须在已准备计划被拒绝时保证其资源可安全析构。异步设备不能使用空回调。仅同步 CPU 测试可传入空操作。
5. `probe` 仅判断能否尝试准备。显式 ID 优先，其次是已验证的精确快照，缺省走原配方。可以提供一个独立的组合策略作为原配方不支持时的最后选项，只接受注册为组合的实现。实际准备后检查工作区与原生捕获能力，失败即报错。准备或执行抛异常都不会自动改用另一实现。正常调用直接使用原始 Plan，保留绑定检查。

```cpp
namespace tune = infini::ops::experimental::tuning;
tune::SelectionSession request(registry, scope, drain, &publication);
auto plan = request.prepare<Contract>(context, args, attrs);
plan.call(context, args);
```

## 离线搜索接口

[search.h](../tools/tuning/search.h) 只供离线工具编译。增加搜索方法只需提供以下方法。候选与已完成的记录均为只读，返回空表示提前结束。

```cpp
std::optional<std::string> ask(
    const std::vector<std::string>& remaining,
    const std::vector<infini::ops::offline::Observation>& history,
    std::size_t remaining_budget);
```

- 宿主在搜索前筛选合法、完成正确性验证的候选与基准。调度器负责去重、每个候选的 ABBA 对照、搜索预算与独立复测。复测只测搜索胜者。验收函数输入为胜者 ID 与复测数据，可按预先确定的噪声和收益规则拒绝发布。拒绝后不晋升亚军。
- 一次测量由 `make_window(id,phase)`、`submit()`、`complete()`、`verify()` 组成。仅中间两步计时。窗口拥有独立输入和资源。清理旧工作、复原参考和预热在窗口外，正常业务中每次发生的准备、参数更新、提交及完成必须在窗口内。设备排队完成不能用主机提交返回代替。异常由窗口所有者负责排空或隔离设备，测量失败时整个实验终止。
- 每次调用都准备时，`submit` 内执行真实的 prepare 和 call。保留 Plan 时只做 call。复测用实际固定和自动入口。两类结果的作用域不同。冷启动窗口、并发吞吐与图回放已有分表维度，专用测量适配器尚待实现。
- [CPU 样例](../tests/test_tuning_search.cc) 的简单接受条件只供开发回归。在同一进程的新 Registry 上重新导入内存字节流，未提供生产来源验证、磁盘持久化服务或正式统计认证。

## 融合与代码生成边界

[region.py](../tools/tuning/region.py) 只对前端已确认无副作用的静态数据流片段建立规范字节串。外部槽位有序，按可观察输出递归访问输入。符号重命名、独立节点的声明次序和属性声明顺序不参与身份。操作数次序、共享节点、输出端口、数值位串、相对存储关系及视图布局均保留。属性由前端先补全默认值并编码为小写十六进制。命中该描述只用于查找模板，不能直接授权替换。

前端仍要确认片段边界、外部读者、别名顺序及收缩后无环。状态写回和控制流不进入这个通用子集。已有明确语义的原位算子使用独立契约。仓外 [FusedAddRmsNorm 样例](../examples/external_composed_norm/consumer/main.cc) 在没有原生默认实现时显式选择 Add 和 RmsNorm 的组合，执行前检查两个子绑定，缺子实现时拒绝。没有合法替代时前端保留原始序列。

在 [A100 离线样例](../examples/offline_selection/README.md) 中，九齿模板从构建参数获得宽度，生成原生镜像。RMSNorm、带残差写回的融合算子和循环状态各自提供输入与数学参考，使用同一个搜索器。尚未实现任意表达式到模板的转换。

通过 `add_for_target` 发布时，冻结的 Registry 解析默认与候选注册记录。选择表保存注册记录，不保存本轮支持判定、内核实例或数据地址。新绑定仍会检查默认和候选双方的资格。旧的未解析记录仍可按名称查询。仅准备阶段需要选型，Plan 执行和已捕获的图不访问选择表。

## 复现

Linux、CMake、Ninja、Python 及固定版本 CPU InfiniRT 已安装，`RT` 指向安装目录。用新的安装前缀。

```bash
cmake -S . -B build-tune -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$RT" -DBUILD_TESTING=ON \
  '-DINFINIOPS_PLATFORM_PACKAGES=cpu/native/add;cpu/native/rms_norm' \
  -DINFINIOPS_PUBLIC_CONTRACTS=normalization/fused_add_rms_norm
cmake --build build-tune -j4
ctest --test-dir build-tune -R experimental_tuning -V
cmake --install build-tune --prefix "$PWD/sdk-tune"
cmake -S examples/external_composed_norm/consumer -B build-norm -G Ninja \
  -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$PWD/sdk-tune;$RT"
cmake --build build-norm -j3
LD_LIBRARY_PATH="$PWD/sdk-tune/lib:$RT/lib" ctest --test-dir build-norm -V
```

## 重复执行同一调用点

```cpp
auto site = session.bind<Contract>(ctx, initial_args, attrs, policy);
for (const auto &args : bindings)
    site.call(ctx, args);
```

每个 site 独占一个已准备的 Plan，固定初始属性和选择快照。只在 eager 使用。创建者须让 Registry、原生上下文和 stream 存活到析构，在原线程、原上下文中释放。不能复制、并发共享或在执行中重入。析构调用 drain，再释放 Plan。回调只依赖设备和流，不得依赖初次调用的分配器或输入地址。

正常调用不重新搜索、编译或准备。每次仍用本次 Context 获取工作区，检查设备、流、缓存代际、张量绑定及实现资格。发生提交异常后弃用当前 site，不重试。更换元数据、策略或上下文时由所有者显式重新绑定。捕获前单独 prepare 并让图持有资源，直到最后一次回放完成。

样例中 site 行比较相同实现的逐次 prepare 加执行与保留 Plan 后执行。建立和退役 site 的成本在复用窗口外。短生命周期、冷启动和模型请求应另测，不能直接用该行推算收益。
