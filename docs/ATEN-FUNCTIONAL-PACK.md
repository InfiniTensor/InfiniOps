# 可选的 ATen 函数式扩展包

这条路径适用于能用普通稠密张量和可序列化属性表达的函数式接口。它独立于默认构建。仓库保存生成规则、样本构造方法和验证工具。目标 SDK 的注册表、样本、分片和资格清单保存在构建目录。

## 生成与选择

1. 在目标环境中运行注册表探测。每个设备与 PyTorch 发行包都要单独探测，包括厂商后缀。探测只读取分发注册表。昇腾和寒武纪要求直接注册 PrivateUse1，其他设备允许上游已注册的组合实现。
2. 在隔离的 CPU 参考环境中构造样本。参考环境需要 PyTorch 的 OpInfo 测试依赖，包括 expecttest。仅处理可信本地 SDK 和样本。采样会调用上游测试代码，不能在设备任务进程内运行。推荐固定参考 SDK 与样本归档，升级时显式审阅差异。
3. 用参考环境和目标注册表生成试验包。完整匹配参数、默认值和返回类型。SDK 变更后重新生成，禁止把旧的检测结果用于新的签名。
4. 通过现有的外部包机制构建和验证。试验包是判定能力的输入，可能包含不能执行的候选。保留全量拒绝和不支持记录。
5. 按实测证据重新发射通过项，重新构建并验证拟发布的制品。切勿将筛选前的库哈希用作发布库哈希。

```sh
python tools/aten_pack/probe.py nvidia build/profile.json

python tools/aten_pack/capture.py build/samples
python tools/aten_pack/generate.py build/trial \
  build/samples/observed.json build/samples/authored.json \
  --dispatch build/profile.json --trial

cmake -S . -B build/sdk \
  -DINFINIOPS_ATEN_MODE=generated \
  -DINFINIOPS_ATEN_TORCH="$TORCH_ROOT" \
  -DINFINIOPS_ATEN_DEVICE=nvidia \
  -DINFINIOPS_PLATFORM_PACKAGES=common/aten/operators \
  -DINFINIOPS_PACKAGE_PATHS="$PWD/build/trial" \
  -DINFINIOPS_ENABLE_PORTABLE=OFF
```

上述配置还需传入目标的 [InfiniRT 与工具链参数](ATEN-OPERATORS.md)。芯片运行环境需要加载对应后端插件。使用共享 runner 的 tensor_cases 格式，在显式流下添加 `--native-only --profile-native --profile-functional --keep-going --require-explicit-stream`。保留 runner 的完整 stdout，包括加载身份行和原始 JSON 行，stderr 另存并在其后追加，防止厂商告警打断 JSON。CPU 不要求设备流。每个目标使用独立进程、库及日志。

```sh
python tools/aten_pack/qualify.py build/trial build/run.log build/result.json \
  --screen --device nvidia --torch "$FULL_TORCH_VERSION" --sha256 "$TESTED_LIBRARY_SHA256"
python tools/aten_pack/generate.py build/selected \
  build/samples/observed.json build/samples/authored.json \
  --dispatch build/profile.json --evidence build/result.json
```

资格检查读取 runner 的用例哈希、预期库 SHA256、设备、流、指定实现和默认路径的正反例，以及直接同步计时。运行不完整、身份不符或出现失败调用时终止认证。完整的联合运行中，个别候选未获资格时输出缺口清单并返回非零。发现后端回到 CPU 的警告时撤销相关资格。嵌套调用需要通过独立进程单测确定调用者，再用 `--nested` 提供上游符号到受影响契约名数组的映射。没有告警不能证明所有内核都在设备上执行。

### 构建与运行身份

每个针对指定 SDK 的 ATen 源码包都在配置阶段独立校验目标设备和完整 Torch 版本。将生成目录作为只读输入，临时文件和日志放到包外。CMake 会将各个源码包、Provider 源码清单和构建选项的摘要嵌入库文件。测试客户端在链接后保存预期库和自身的摘要。更新包或 SDK 时需重新构建库和客户端。

在 Linux 测试主机上使用 `HOST_BOOTSTRAP` 加载库和测试插件。宿主在同一进程中加载完成后、调用测试入口前执行以下代码。将本仓库的 `testing` 目录或安装目录的 `share/InfiniOps/testing` 加入 Python 模块搜索路径。

```python
from fingerprint_sdk import verify_loaded

verify_loaded(sdk_library, runner_plugin, device_name, torch.__version__)
```

该调用读取当前进程映射的设备号、文件编号和路径，核对实际加载的 InfiniOps、客户端和 InfiniRT。InfiniRT 的可执行映射必须唯一，文件摘要必须匹配构建时绑定的 runtime。验证成功才输出 `INFINIOPS_VERIFIED` 行。测试主机和采集的完整日志属于可信输入。单独的 C++ 开发运行、未核对映射的日志及旧版日志均不能作为发布凭据。多个测试客户端分担同一包时，通过可重复的 `--additional-log` 分别传入完整日志。所有客户端必须使用同一库，每个日志独立核对运行清单、计时和汇总。归档时保存原包、SDK、客户端和未删减日志。

资格工具扫描每份完整进程日志，包括第一份清单前与汇总后的告警。合并采集标准输出与标准错误，保留每份进程日志的边界。可以将设备事件写成 `{"record":"warning","symbol":"aten::example","code":"cpu_fallback"}`。确认发生 CPU 回退、缺失自动微分内核或后端降精度后，撤销受影响项。无法确定相关调用时终止核验。

命令行在输出 JSON 同级的 `logs` 目录按摘要保留可重放的完整日志，跨包共享同一份记录。可以通过 `--archive DIR` 选择独立目录。Python 接口 `evaluate(..., archive=directory)` 使用同样的机制，省略 archive 时在返回对象内保存完整文本。日志和 JSON 都应放在源码包外。归档迁移后可在 `transcripts` 中更新日志目录位置，工具仍会核验每份日志的内容摘要。筛选器和晋级工具会从原始日志重新计算所有入口、用例、状态、时延、汇总与身份，再与完整报告比较。单独提供汇总、修改计时或丢失反例都不能晋级。

### 独立正例与精度校验

每个契约至少保留两个不同输入的必测正例。扩展精度探针可按 SDK 能力移除，不能替代必测正例。生成器按公开输入和结果收集 dtype，求导时内部丢弃的前向索引不属于公开类型。套件可通过 `rejected_dtypes` 声明当前 SDK 明确排除的存储类型，必须为每个排除项提供契约级拒绝用例。

浮点输出可显式设置非负且有限的 `rtol`，默认为零。每个元素独立比较 `abs(actual - reference) <= atol + rtol * abs(reference)`。新增的第二组 FP32 正例在已有非零绝对容差时使用 `rtol = 1e-6`，使大幅值的单次浮点舍入不会被固定绝对误差判错。零参考值仍只使用绝对容差。整数、布尔、只读张量和要求精确一致的正例不使用这个相对项。用例指纹包含容差配置，变更后须重新验证。


## 契约范围

- `--mode forward` 发射能直接调用的上游函数式签名，包括上游原有的反向入口。`--mode backward` 补充缺少现成反向契约的一阶向量雅可比积。默认 `both` 合并两类。清单的 `vjp` 是推导反向子集，统计上游接口时应扣除。
- 导数按参数及列表顺序返回所有浮点输入的梯度。调用方传入对应浮点结果的上游梯度。执行期间临时打开自动微分，用局部叶子重算，不写用户张量的梯度字段。重算、临时图和内存分配都计入直接调用。禁止依赖隐式随机状态。某 SDK 支持正向仍可能缺失对应导数。
- 每份定义有一个声明、共享版本规则、独立的实现注册和标准测试。稠密连续输入和独立输出由 InfiniRT 持有。ATen 分配临时结果，所有结果的类型、设备和形状通过检查后才复制到调用方缓冲区。执行时仍由上游检查具体参数及数学约束，prepare 不提供完整的输出推导。当前实现不保证零临时显存。
- 每个生成项用小型非空 CPU 样本验证绑定，再用重叠输出验证拒绝行为。多输出拒绝时检查所有缓冲区。数值参考和实现共享上游库，只能验证接口映射和跨后端一致性。单一样本不代表完整形状、精度、布局、异常值或梯度正确性。LU、QR 和 SVD 等非唯一中间结果仍需更合适的独立残差判据。
- 不生成手写回退。既有契约按注册器选择其他合格实现，函数式新契约使用已注册的同设备直接或组合路径。没有其他实现时由清单记录缺口。禁止把一次执行中的异常当作安全重试信号，尤其是已提交异步工作时。
- 稀疏、嵌套、复数、量化对象和随机状态需要先定义存储、别名、状态或工作区契约。携带索引或保存前向数据的私有接口需要单独审核合法输入。不得将注册表的条目数当作可调用算子数。

## 精度与证据

生成试验包和筛选包时可在上述两次生成命令中都加入 `--precision float16 bfloat16`。用 `--include names.txt` 限定实验范围，每行一个生成名称，缺项会导致生成失败。两次生成须使用相同的版本、注册表、输入、精度顺序与范围。试验包和筛选包均检查目标平台和完整 Torch 版本。请用新目录重新生成旧版未写入目标信息的包。

- 每种精度独立转换数据输入，保留索引、掩码和部分累加器。CPU 上按转换后的输入重新计算参考结果，检查形状、输出类型、属性和 RNG 状态。参考重放失败的项目写入 `manifest.json` 的 `precision` 字段。
- `qualify.py` 分别核对每条用例在指定实现、公开默认入口上的状态。缺失、重复、未通过、跨 SDK 的记录都不能为对应测试授予资格。输出中的 `failed` 是整项问题，`failed_precision` 是额外精度问题，任一非空时进程均返回非零。审核后可以用该结果生成通过子集，新增精度单独失败不会移除该算子的基础用例。
- 缺失自动微分内核的告警即使数值吻合也要定位。使用独立进程缩小触发范围，以 `--nested` 映射后端符号至受影响的 VJP 名称，撤销这些项。无法归因时停止资格检查。
- 契约的 `dtypes` 是最终公开签名中张量的存储类型并集。反向算子在改写签名后收集类型，保留实际输入索引和公开列表成员，排除仅在重算前向时使用的内部结果。不要据此推测每个参数的所有类型组合都可运行。记录通过的用例哈希、形状和各参数 dtype。严格绝对容差失败时保留原始差异，另做误差与算法分析。

## 元数据校验与跨版本复核

函数式包使用同一套规则生成 C++ 预检和对应负例。可静态推断的约束涵盖归约轴与输出形状、索引类型、广播、部分矩阵和空间变换、浮点叶子与梯度的顺序和元数据。验证只读张量描述符，不触发设备计算或同步。不要从某个样本的具体尺寸推断整个算子的合法尺寸。尤其要区分空轴列表、缺省轴和负轴，逐点反向也可能需要广播。

公开的存储类型集合不能单独证明某种参数组合可用。审计报告的 `static_relations` 表示生成器提供了额外的参数或结果关系检查，其中仍可能有执行期约束。`deferred_relations` 表示生成器只确定了通用存储、布局和别名规则。依赖输入值、上游类型提升或无法静态推断的形状仍交给目标实现处理。函数式物化路径会先检查所有返回值的类型、设备和尺寸，再复制到调用者的输出。两类结果都需要目标 SDK 的真实执行证据。

生成声明的 `functional` 字段保留必填属性、实虚对表示、可空输出槽和默认生成器副作用。返回值按 `output_aliasing` 声明物化。缺少上游必填属性时，测试生成失败，C++ 接口也不提供空属性默认值。对于仅支持实数表示的 STFT，省略返回模式时选择实数对。显式传入不支持的模式应在提交前拒绝。

结果长度依赖输入值时，调用者提供期望形状。预检约束可确定的维度、索引类型和长度上界，执行后再检查精确长度。关闭去重辅助结果时，已验证的空槽不读取后端未定义的占位结果。启用辅助结果时仍核验实际返回值。随机调用的非法样本数、标量分布参数或错误输出元数据应在消耗随机状态前拒绝。张量中概率、标准差等值的合法性由目标实现判定。

审计输出 `relation_coverage` 按结果槽区分形状关系、类型关系、可空声明、空结果正例和列表长度，并分别统计正例的输入布局与属性变化。该统计不等于形状公式完备性或设备支持率。对原生独立规则保留空统计。需要独立主机对照时，在启用测试的构建中增加 `-DINFINIOPS_TEST_TORCH_METADATA=ON`。构建用主机 PyTorch 计算参考形状，CTest 中的 `torch_metadata_reference` 将其与 C++ 元数据函数比较。更换主机 Torch 后应重新生成参考源文件。

可在不导入 PyTorch 的情况下，从旧版函数式生成包重建**待测包**。源目录保留不变，生成的目录必须是新目录。旧资格不会随新包转移。其他工具如需更新 SDK 绑定，应在编译前完成。

```sh
python3 tools/aten_pack/metadata.py build/old-package build/new-trial
python3 tools/aten_pack/identity.py build/new-trial
python3 tools/check_generated_packages.py build/new-trial --output build/current.json
python3 tools/check_generated_packages.py build/other-trial --compare build/current.json --output build/other.json
```

多份捕获文件按规范化上游签名合并。相同输入和参考结果去重，参考结果冲突时生成失败。额外的可回放输入在已选接口与类型范围内加入必测用例，包内 `captures.json` 记录来源摘要和选取情况。输入文件交换顺序不影响选取结果。

对同一 SDK 的所有包在单次调用中传入。跨版本检查可重复指定 `--compare`，以先前的各端报告为参照。针对共同契约键，忽略安装头位置，允许可具体化的标量 SymInt 与 int 声明差异。公开参数顺序、语义、属性默认值和规则版本等不一致均会使检查失败。设备能力和存储类型差异单列。仅在一端出现的契约计入可用范围差异。此检查不替代跨设备数值验证。

### 数值性质和随机状态

在与测试 SDK 一致的运行环境中执行以下补充检查。可将设备改为对应的本地可见设备名，并传入本次构建实际选中的函数式包。

```sh
python3 -B tools/aten_pack/properties.py --device cuda:0 \
  --packages build/functional build/additional --output build/properties.json
```

检查按清单中的精确重载选择。矩阵分解使用重构残差和正交性等判据，随机算子检查重放、分布和拒绝时状态保持。报告中的 `missing_from_packages` 只表示这些性质检查没有匹配到相应重载。该工具直接调用 ATen。已编译的公开入口和指定实现还需单独跑完整测试。检查随机副作用时，可以在相同初始状态下分别执行正例序列和插入拒绝用例的同一序列，核对前后生成器状态与拒绝用例的输出哨兵。

计时回归应将构建、正确性验收和性能对照分开。固定同一张空闲卡、线程配置、显式流、预热和类型探针开关。先运行候选、基线、基线、候选，再运行相反顺序。只比较两版中用例摘要、入口和指定实现一致的有效调用，分别记录新增、未取得资格和缺失的调用。对超线样本单独复测所属契约的全部用例，保留两种顺序的原始记录。

## 批量执行与计时

在每台测试主机上用 `python3 tools/run_device_matrix.py jobs.json build/logs` 运行本地进程。下例的两个可执行文件由部署环境提供，空闲检查须验证指定物理卡上的任务、使用率、显存和健康状态，未知或繁忙均返回非零。环境变量必须与资源编号匹配。每次使用新输出目录。

```json
[
  {
    "id": "cuda0-run1",
    "resource": "nodeA-gpu0",
    "idle": ["./check-idle", "0"],
    "env": {"CUDA_VISIBLE_DEVICES": "0"},
    "argv": ["./run-suite", "--device", "nvidia", "--device-index", "0",
             "--require-explicit-stream", "--profile-native", "--profile-functional",
             "--native-only", "--keep-going"]
  }
]
```

同一资源名串行，不同资源并发。每项启动前连续检查两次空闲，检查失败则跳过并返回非零。共享目录的文件锁只协调同样使用该目录和资源名的进程。多调度端应在远端主机统一上锁。锁无法约束其他用户，长任务需要分批复查。使用 `summary.json` 判断执行状态，分别保留 stdout 和 stderr。资格审核前按顺序拼接两份日志，避免遗漏设备告警。

`--profile-native` 只计指定实现已准备好的 `Plan.call`。`--profile-functional` 计公开默认调用，不能与指定实现、列举或静态检查选项同用。两者均在调用前同步，计时包含调用及完成同步。每个样本重新装载输入并验证输出。输入准备和结果回读在计时区间外。

用 `python3 tools/compare_runner_paths.py build/logs/cuda0-run1/stdout.log paired.csv` 核对同一次执行的设备、构建摘要、用例及哈希。每条路径取七次计时中位数，按用例计算 `100 × (functional_us / plan_us − 1)`。同一用例有多个指定实现时，保留全部配对，按用例汇总时避免重复加权。默认入口可能选中不同实现，耗时差包含选路、校验和执行差异。仅对通过的匹配项给出计时，另查完整日志确认缺测与失败。

## 扩展已有的 ATen 包

补充样本覆盖工厂函数、索引列表、线性代数和循环算子。仅接收目标 SDK 中登记的 ATen 签名。Python 负责离线生成和数值参考，调用时不向 torch.library 注册回调。工厂函数使用输出张量的设备，索引列表目前只接受全部给定的张量。

```sh
python3 -B tools/aten_pack/generate.py build/extra-trial \
  --dispatch build/profile.json --mode forward --trial \
  --supplement build/base/manifest.json
```

按照前文的方式用 `qualify.py` 核验扩展包。用同一份生成输入把 `--trial` 替换为 `--evidence build/extra-evidence.json`，输出至新目录。基础包用 `--mode both`，扩展包用 `--mode forward`。两个筛选结果均为新的试验包，保留筛选来源，撤销旧库资格。执行下面的命令组合两个候选。

```sh
PYTHONPATH=tools python3 -B -m aten_pack.compose build/base build/extra build/combined --trial
```

将组合目录作为单一外部包重新编译。组合工具核对目标、支持头及契约冲突。`compose --trial` 允许组合未核验的输入。省略此选项时，两个输入须已通过严格晋级且当前内容与认证记录相符。组合结果始终处于试验状态。任何组合均需对新库独立重测，不能沿用输入包的库哈希。直接 ATen 与重算 VJP 分别计数。不要按 dtype、设备数、原位或 out 重载累加。

## 直写输出

生成器依据参考 SDK 的 pointwise 标签、参数类型、输出可写别名和目标注册表匹配唯一的输出变体。只考虑普通张量输入、单个张量输出、无别名和有同类型浮点或布尔输出参考的调用。`out_routes.json` 给出可用的候选，不能用该清单代替设备核验。运行时还要满足相同形状、已验证的输入输出类型组合、同设备、连续存储和目标独占条件。需要广播、类型提升或多结果检查时保留原来的函数式调用和验证后写回。非连续布局仍受稠密契约限制。

对于缺少 pointwise 标签的双输入导数，生成器只尝试具有 grad_output 输入和 grad_input 输出约定的唯一重载。在多个秩的 Meta 张量上检查函数式结果的形状和类型、输出对象身份和形状。任一项不满足就保留函数式路径。Meta 探测只筛选候选，实际输入仍需满足运行时保护，准入仍要求目标设备对照测试。

直写路径在分发前完成契约和元数据检查，分发后检查返回张量身份及原有地址。设备执行失败时传播异常，不在同一缓冲区上静默重试。设备已发射工作的情况下，调用方应丢弃失败调用的输出。支持条件拒绝的调用不应更改目的缓冲区。

## 按参数请求一阶梯度

`--mode gradients` 从 `tools/aten_pack/gradients.py` 的声明生成指定梯度。它只需要目标注册表，不接受外部捕获文件。每份声明列出前向签名、求导参数和只依赖形状的输入。只有经审查确认导数与该输入值无关时才可使用目标的元数据，生成器会在例子上以零替换输入再比较梯度，这个测试不能替代数学审查。实际运算在目标设备创建标量零并扩展为所需的形状，不读取未初始化的目标。前向执行和反向传播产生的中间结果可能仍占显存。

```sh
python3 tools/aten_pack/generate.py build/grad-trial --mode gradients \
  --dispatch build/profile.json --precision float16 bfloat16 --trial
PYTHONPATH=tools python3 -m aten_pack.compose build/combined build/grad-trial build/full-trial --trial
```

读取顺序是上游梯度、需要保留数值的前向输入。输出按声明中求导参数的顺序排列。多输出都通过元数据检查后才写入。参数列表与自动枚举的 VJP 有区别，调用方式在各个生成的签名和测试中给出，均不重复计入 ATen 前向数量。通用自动微分会重新运行前向，不能承诺专用反向内核的时延与显存消耗。正式制品须对每一目标独立核验。

## 接口边界

复数接口在外部采用连续 FP32 或 FP64 末维实虚对。声明的输入和输出明确记录哪一轴是附加的实虚轴，调用 ATen 时恢复复数视图。其余张量形状和维度参数均按逻辑复数张量解释。只在显式允许空结果的契约接受零元素输出，仍须核对各输出的设备、形状及类型。随机候选须额外检查状态及采样语义，不能仅凭确定性边界测试证明整个概率分布正确。

[额外 ATen 变体及精度筛选](ATEN-ADDITIONAL.md)和[多状态算子包](../tools/aten_state_pack/README.md)可以独立生成。合并构建时将包根目录作为 CMake 列表传入 `INFINIOPS_PACKAGE_PATHS`。设备注册和输入域各自核验，禁止在缺少实现时将计算转回 CPU。

## 组合试验包的精度筛选与联合核验

对 `compose --trial` 生成的组合包，先在每个目标 SDK 上执行包含全部精度探针的测试。构建时关闭 Portable，设备端使用显式流，runner 同时开启 `--native-only --profile-native --profile-functional --keep-going --dtype-coverage`。分别保存原包、实际加载的库与完整日志。下面的设备名、Torch 完整版本和库摘要取自本次目标环境，输出使用新路径。

```sh
python3 -B tools/aten_pack/qualify.py build/full-trial build/screen.log build/screen.json \
  --screen --device "$DEVICE" --torch "$FULL_TORCH_VERSION" --sha256 "$TRIAL_LIBRARY_SHA256"
```

`--screen` 只输出筛选证据，始终禁止直接晋级。除完整成功记录外，它还接受与完整选择和逐条记录匹配的 `FAILED` 或 `INCOMPLETE` 终止行。截断日志、缺失计时、运行时身份错误和未确认的告警仍会中断检查。通过 `screen_findings` 区分资格预检拒绝和调用失败。若返回非零，先确认本次生成了新证据，核对日志是否完整、是否发生设备或加载异常。只有基础契约全部通过、问题仅限可选精度时，才执行下面的命令。保留其他提供方的所有失败记录并单独处理。若无精度缺口，可直接对原组合试验包做联合核验。

```sh
python3 -B tools/aten_pack/narrow.py build/full-trial build/screen.json build/reduced-trial
```

- `narrow.py` 核对输入包摘要、设备、Torch 版本和每份契约的正例集合。它只移除 `precision` 中标为 `added` 且出现在 `failed_precision` 中的扩展精度，收窄公开契约的 dtype 集合并同步测试集。若保留的输入、结果或索引仍使用该类型，工具拒绝输出，须另行审查契约。
- 输出仍是试验包。`manifest.json` 的 `excluded_precision_cases` 按用例 ID 保存 dtype、用例摘要、原因、原包和原库摘要。保留原测试输入，后续 SDK 升级时从完整候选重新验证。仅替换清单不会改变已加载二进制的行为。
- 将 `INFINIOPS_PACKAGE_PATHS` 中的原包路径替换为新目录，重新生成契约、构建库与 runner。按相同方式重跑全部保留用例，确认被移除类型已由生成的契约校验拒绝。每个设备和 SDK 分开保存最终证据。

```sh
python3 -B tools/aten_pack/qualify.py build/reduced-trial build/joint.log build/joint.json \
  --joint --device "$DEVICE" --torch "$FULL_TORCH_VERSION" --sha256 "$REBUILT_LIBRARY_SHA256"
```

默认和 `--joint` 模式都要求完整的多提供方运行，包括选择清单、逐条记录和汇总。先检查全局的设备、库摘要、用例身份、调用路径、计时和计数，再核验本包的指定实现与公开默认入口。其他实现通过不能替代本包的指定实现。默认入口在选中提供方前预期拒绝非法输入时，允许提供方为空。任何失败调用、缺失汇总或未支持的必测样本都阻止联合核验通过。

发布前必须独立核对进程实际加载的库、SDK 与构建产物，审查设备告警及剩余缺口，并通过各包自身的资格检查。`development_pass` 仅表明开发运行完成。联合检查成功且 `failed` 和 `failed_precision` 均为空后，才可对本包调用 `aten_pack.qualify.certify` 写入最终实测摘要，或在最后一次严格核验时传入 `--certify` 原地晋级。此操作原地更新清单，归档时另存核验前的试验包和对应日志。任何生成源码、契约、测试、SDK 或目标库变化均需重新核验。

## 单独选择纯主机包的编译器

如果设备编译器编译主机分发代码的开销过高，可在全新的构建目录中给普通 C++ 包显式选择兼容的主机编译器。例如将以下参数追加到前面的配置命令，仅列出实际组装的包。

```sh
-DCMAKE_PROJECT_InfiniOps_INCLUDE="$PWD/tools/host_compiler/select.cmake" \
-DINFINIOPS_HOST_CXX="$(command -v c++)" \
-DINFINIOPS_HOST_PACKAGES='aten_functional;aten_additional;aten_routing'
```

需要 CMake 3.19 以上及 Ninja 或 Unix Makefiles。默认不启用。此选项保留项目工具链的标志、依赖、链接器和 ABI 设置。只改变所选目标的 C++ 编译命令。包列表是构建者对纯主机源码的声明，扩展名不能识别嵌入 C++ 的设备代码。禁止选择需要设备编译、已有编译启动器、使用不同标准库 ABI 或无法接受相同编译参数的包。配置会拒绝未知包、已声明的 CUDA 包、已有启动器及非普通 C++ 源文件。

记录两套实际编译器版本、参数和生成库指纹。切换编译器后重建并重新做双入口资格验证、显式流和交替顺序的直接调用对比。只有在目标 SDK 下复测获益且数值通过后才应采用该构建配置。

### 与在线选择共存的即时偏好

`preferences.py --group-volume` 在布局分组基础上，增加最后一个张量的类型和最大逻辑元素数的二进制位数。布局由首个张量类型、是否含空张量和是否含非连续张量描述。生成和运行必须以相同的参数顺序遍历。任一测量无法匹配样本指纹时，拒绝为该契约生成偏好。

同组至少一例须在两个相反次序的四对测量中都确认原公开入口慢于基线和指定实现。若组内有一对测量显示指定实现比原公开入口同时慢超过 10% 和 2 微秒，也不启用该组。该结论只针对测量时的构建和设备环境。部署前仍须用新库重跑正确性和性能验证。

`--share-online` 显式允许测量偏好与在线候选共存。即时调用先验证契约，按正常顺序确定支持当前输入的默认实现（含已注册的扩展域），在该实现和候选都满足绑定约束时使用命中的偏好。候选本身不能扩大支持范围。未命中或不支持时交给在线选择和正常调度。准备或执行失败会直接返回错误。指定实现、组合子调用、保留计划及捕获不会套用这种即时偏好。张量分配、流与内存生命周期仍由 InfiniRT 负责。

当同一规模内的不同维数由不同实现支持时，可选用 `--group-rank`。它同时启用规模分组，再区分首个实际张量的维数。跳过缺省参数和空列表，标量的维数为 0。缺少独立收益证据的分组保持正常调度。应按部署环境统一生成该策略并复核全量用例。

如有全部实现的后续配对数据，可传入 `--competition FIRST REVERSE`。两份文件的基线必须是原偏好的候选库，分别包含两种顺序下同一构建的测量。每个选中分组的所有已测输入均须匹配内容指纹。只有同一指定实现在两个构建、两种顺序的每对直接测量中都比 ATen 快超过 10% 和 2 微秒，才有资格替换该契约的 ATen 偏好。多名候选满足时选择中位耗时最低者，缺少完整证据时保留原偏好。实际是否加速仍以重新组装后的公开入口测量为准。

`--competition` 生成的首轮候选需要测量公开入口。保留原分组库和候选库的策略清单与构建指纹。以同一对照库、相同输入、相反次序分别测量两份库，传入 `--public-trials BASE BASE_REVERSE TRIAL TRIAL_REVERSE`。每个文件中 B 列对应被测库。只有候选公开入口在所有选中样本和四对计时上都达到上述收益门槛才保留。缺少公开配对或收益不足时恢复原偏好，指纹矛盾直接报错。调用方需确认试验库由对应候选清单构建，耗时表本身无法证明内部选中了哪个实现。再次组装后需复核新库。
