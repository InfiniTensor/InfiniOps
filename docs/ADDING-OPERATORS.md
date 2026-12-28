# InfiniOps 算子开发规范

批量接入第三方算子库时，参见[生成式 Provider 的映射、回退与验证](GENERATED-PROVIDERS.md)。

公共声明归算子族，实现归平台包，共享测试归算子族。旧签名、数字 slot 和默认选路归
`legacy/` 与发布配方。新实现由同一 Registry 选择成 Plan，由 provider 准备和执行。

算子之间存在维数限制、可选参数或不同数值承诺时，先阅读[算子族与可替换性](OPERATOR-FAMILIES.md)。

新增架构或融合算子前，先按[目录归属](OPERATOR-FAMILIES.md#如何选择唯一的目录)选择语义族，并对照[命名与特化边界](OPERATOR-NAMING.md)确定公开签名。

## 关联算子的组织

先按公开语义划分契约。可通过参数组合的语义，例如卷积的步幅、膨胀和分组，在同一规则中校验。保持独立签名的入口可以共享参数规范化和形状推导。新建实现时按支持域选择角色，扩展布局或类型的实现用 `DOMAIN`，与现有实现重叠且允许同一次调用互换的实现用 `CANDIDATE`。产品包在需要显式组织发布策略时使用 `GROUP`。不要用版本后缀区分内核的限制。

同一族可以复用内部数据视图、索引和设备代码，例如 `providers/common/marlin/layout.h`。每个实现文件只注册自己负责的契约。公共规则决定语义是否合法，具体实现再检查设备、布局、容量和流的限制。每个实现需有至少一个直接命中的手写正例，测试期望值独立于内核计算。

## 普通算子的默认写法

参考 [Square](../examples/source_package/ops/arithmetic/square/impl_0001.cc)。继承
`sdk::Implementation<Op>`，在匿名命名空间里写 `struct Impl`，实现 `execute`。
用 `INFINIOPS_IMPLEMENTATION(PRIMARY, Impl)` 或 `INFINIOPS_IMPLEMENTATION(VARIANT, Impl)` 指明角色。
基类提供契约摘要、工厂、零工作区、默认不可捕获及契约范围内的支持判定。
只支持连续张量等子集时再写 `supports`。准备几何信息时可提供接收
`const Context &, const Args &, const Attrs &` 的构造函数，执行时从实参读取地址。
只在有额外资源、状态或图能力时实现相应协议。

同一工具链先用 PRIMARY 注册默认实现，其他实现用 VARIANT。对已通过数值测试、允许在真实调用之间交替的纯计算实现，
包含 `<infini/ops/online.h>` 并用 `INFINIOPS_IMPLEMENTATION(CANDIDATE, Impl)` 可参加[在线选型](EXPERIMENTAL-TUNING.md)。
对默认实现无法处理的合法输入，可用 `INFINIOPS_IMPLEMENTATION(DOMAIN, Impl)` 扩展支持范围。各角色共用契约、资格判断和执行接口。默认共享测试会枚举
注册的实现，各实现至少要实际算对一个正例。全部拒绝或仅收到预期负例都会报缺项。
狭窄实现没有可命中的共同输入时，需要扩充一次公共数据。保留 `--provider ID` 定向诊断。
DOMAIN 默认只扩展已有入口。经过公开接口、工作区、别名和显式流测试的独立域实现，可以在实现类中声明
`static constexpr auto domain_role = sdk::DomainRole::Standalone;`。用 GROUP 注册时等价地调用
`registry.add_domain(std::move(provider), sdk::DomainRole::Standalone)`。
只有当前设备无可用主实现、无既定默认策略、未受产品显式策略限制，且只有一个符合条件的独立域时，
冻结注册表才会推断受限默认实现。每次仍按输入资格检查。多个独立域需要明确选择默认实现。
VARIANT 和 CANDIDATE 均不参与这项推断。点名调用严格匹配指定实现，执行失败后不得切换实现。

拒绝当前绑定时，`supports` 可用 `Support::No("domain.layout: input must be contiguous")`
报告第一个不满足的条件。通用类别包括 `device`、`stream`、`dtype`、`shape`、`layout`、
`attribute`、`optional`。消息中说明参数名和要求，测试程序会另行记录实际绑定的类型、形状和步长。

新代码包含 `<infini/ops/contracts/all.h>` 可使用 `infini::ops::current::add`。
`current` 直接引用同名的 `functional` 函数。公共名称由声明指定，裁剪 SDK 不会让同一个名字改指其他语义。
例如 `add` 同时支持 CPU FP32 和其他数据类型。实现是否可用以当前设备的支持查询为准。
普通实现无需填写包注册名。多个相关视图需要一起注册时，用 `INFINIOPS_IMPLEMENTATION(GROUP, Type)`。Type 必须有唯一名称并定义 `static void publish(sdk::Registry &)`。在其中用契约类型逐一注册。
生产安装可以指定 `-DINFINIOPS_INSTALL_TESTING=OFF` 排除测试工具、执行器头和用例。

## 接入时改哪些文件

| 场景 | 最小改动 | 何时需要额外改动 |
| --- | --- | --- |
| 给已有契约增加实现 | 在已配置的普通实现树中加一个文件，使用 `INFINIOPS_IMPLEMENTATION(VARIANT, Impl)` | 包显式列出源码时更新包自己的入口。新增支持域时补共享用例。用户明确要求改变发行默认时更新对应配方 |
| 增加一个新算子 | `contracts/<family>/<op>.json`、一个 provider 实现、`suites/<family>/<op>.json` | 复用已有规则才能保持三份内容。新语义需要额外校验规则，多文件内核或厂商库需要包配置 |
| 为现有算子接入一个新平台 | 首次建立平台包与工具链配置，此后按契约逐项添加实现 | 有新 InfiniRT 设备类型时更新设备目录并固定 RT 版本。新增平台的测试资源适配由该平台测试包注册 |
| 迁入 master 的旧接口 | 保持原签名、可用性和 slot，增加或复用现代契约、实现与共享套件 | 对应 `legacy/` 生成映射和配方需单独更新，并做固定调用方的零源码修改重编 |

可直接参照 [Square 仓外包](../examples/source_package) 的三文件首实现和单文件备选。
[Add 仓外样例](../examples/external_provider/add_reverse.cc) 演示已有契约的显式包接入。

## 普通实现的目录约定

平台和编译工具链各配置一次。普通实现放在
`providers/<platform>/<toolchain>/ops/<family>/<op>/<implementation>.<ext>`。

- 实现文件名以小写字母开头，后续允许小写字母、数字和下划线。推荐用描述算法的名字，例如
  [strided.cc](../providers/nvidia/cublas/ops/linear_algebra/gemm_accumulate/strided.cc)。
  已有的 `impl_0001.cc` 等名字继续有效。文件名参与选集、调优身份和来源锁，发布后保持稳定。
- 普通实现的 ID 由 `<树名>.<设备>.<族>.<契约文件名>.<实现文件名>` 自动生成，文件名不含扩展名。
  链接符号由同一构建目标派生。同目录不同扩展名不能复用同一个文件名主体。
  需要固定公开身份时由实现提供静态 `provider_id()`。PRIMARY 和 VARIANT 定义角色，文件名没有默认或调优优先级。
- 训练配方启用 `INFINIOPS_DISCOVER_PLATFORM` 和 `INFINIOPS_ALL_CONTRACTS`。增删普通实现、
  定义和同路径套件后直接构建即可。精简发布配方可按文件名锁定成员。
  在精简产品中可单独启用 `-DINFINIOPS_DISCOVER_PLATFORM=cpu`，由选中的实现带入其契约。
  只显式选择老包的发布配方继续保持原成员集合。
- 通用加法只有一个定义 `arithmetic/add`，包括广播、alpha 和合法别名。CPU 和 NVIDIA 使用
  `cpu.native.add`、`nvidia.cuda.add`。显式选择旧 ID 的工具需更新并重新生成调优表。
  版本化规则头和契约键保留原摘要，旧包目录不再参与发现。
- 形状、布局和对齐资格写在支持判定中。仅 tile 参数不同、共享实现且由内部策略选择时，
  可在准备阶段决定参数并保存在 Plan 中。需要独立调优或显式选择时，为每个候选提供稳定 ID，
  可复用同一份模板或由 DSL 包批量生成。变更候选内容时重新核对来源锁和调优表。
  任何选择都在提交前完成，重绑仍须满足原 Plan 的资格。

以 [Square 仓外包](../examples/source_package) 为例。在已配置的目录中只加入以下三份内容。

```text
contracts/arithmetic/square.json
ops/arithmetic/square/impl_0001.cc
suites/arithmetic/square.json
```

新增连续布局实现时，只加入 `ops/arithmetic/square/impl_0002.cc`。此示例的首实现支持 FP32 和 FP64，
第二实现只支持连续 FP32。`--list-providers` 可查构建后的实际 ID。
仓内使用相同结构，将 `ops/` 放在 `providers/cpu/native/` 下，声明和用例放在项目根下对应目录。
新文件由原构建命令自动发现，不用逐项修改 CMake 或手写注册清单。

```sh
# 选一条路径。先令 CMAKE_PREFIX_PATH 指向可用的 InfiniRT。
cmake -S . -B build-local -DINFINIOPS_PLATFORM_PACKAGES=cpu/native/ops
cmake -S . -B build-example -DINFINIOPS_PACKAGE_PATHS="$PWD/examples/source_package"
cmake --build build-example --parallel
ctest --test-dir build-example -R public_shared_suites --output-on-failure
build-example/infiniops_shared_suites --device cpu --list-providers
build-example/infiniops_shared_suites --device cpu --provider example_native.cpu.arithmetic.square.impl_0002 --case example.square@1:Tensor.out/signed
```

- 包入口只需一次 `infiniops_add_implementation_tree`。已有 CPU、CUDA 示例分别选择
  `cpu/native/ops`、`nvidia/cuda/ops`。其他平台入口见下表。工具链包声明语言、后缀、库、编译参数与共享头。
  普通路径每个文件只写一次无条件注册。设备来自工具链包；契约来自所在目录并与实现类型核对。
- 用 `INFINIOPS_IMPLEMENTATION(PRIMARY, Impl)` 注册新契约的首实现。
  同一设备已有首实现，或已有设备无关实现时，拒绝重复申请。其他实现使用 `INFINIOPS_IMPLEMENTATION(VARIANT, Impl)`，
  允许显式选择，排除在隐式默认推断之外。启用调优后，普通备选自动参与即时调用的资格检查。捕获、长期复用和旧 slot 各有单独约束。
  只有备选时请显式给出 ID。自动调优产品换版后需核对部署摘要，失配的离线表必须重新验证。
- 开发时仅扫描选中的实现树。发布时使用 `INFINIOPS_FILES_<树名>` 选择精确成员，
  例如 `-DINFINIOPS_FILES_example_native=arithmetic/square/impl_0001.cc`，并固定来源锁。
  采用上述目录的仓外包按选中实现所需的契约路径裁剪声明和用例。不同公开面用不同安装前缀。
- 安装后用 `infiniops_attach_provider(TARGET app ROOT <包目录>)` 装配已发布契约。
  调用 `sdk::register_local_providers(registry)`，按需设定显式策略，再调用 `registry.freeze()`。
  局部装配不修改全局注册表。同一构建内，各消费目标可从同一目录独立选择实现，重叠的实现只编译一次。
  纯实现树按消费目录初始化工具链。混合显式目标和实现树时，共用的语言与导入依赖须在共同父目录准备。
  需要更严格的地址对齐条件时，使用显式包和 `add_binding_limited`，避免重绑时放宽资格。
- 所有公开套件都直接声明 `"component": {"format": "tensor_cases"}`，通过 Session
  运行，设备来自测试配方。仅在 `"expect_reject":"contract"` 反例中用 `views` 描述同起点、同类型、同初值视图。
  候选的窄域拒绝用 `--provider` 和 `--case` 单独测试。每个新增实现须显式跑通至少一项正例。
  拒绝用例单列，不计入执行数。可选的 `oracle` 和 `external_driver` 只提供额外检查。
- [九齿 AOT 扩展](../examples/external_ninetoothed_rms/variants) 在已有 FP32 行归一化绑定下，
  每个变体只增加一个 `.py`。该示例从文件名生成 ID，已发布的文件不可随意改名。编译器、架构、宽度和镜像锁由专用包处理。需要新 ABI、
  多契约或资源协议的复杂算子保留显式包，普通实现不需要复制这些构建规则。

完整接入检查可运行 `python -B tests/check_source_admission.py <RT安装前缀>`，加
`--tuning` 可覆盖调优构建。检查内容包括 3+1 文件差异、增量删除、默认隔离和安装后调用。

### 先定义什么，再实现什么

先用一份 `contracts/arithmetic/square.json` 说明算子做什么、允许哪些数据类型和限制。

```json
{
  "id": "example.square",
  "version": 1,
  "elementwise": "unary",
  "dtypes": ["float32", "float64"],
  "semantics": "Multiply each element by itself.",
  "limits": "Input and output shapes match. No overlapping outputs."
}
```

- `unary` 使用 `input → out`，输入输出形状和类型相同。
- `binary` 使用 `input, other → out`，按尾维广播，三个张量的类型相同。
- 两者都允许非负步长，默认输出和输入不重叠，允许任意设备声明实现。形状和存储检查由生成器绑定。
  例如上述 Square 接受 FP32 和 FP64，但拒绝 FP32 输入配 FP64 输出。
- 从 ID 末段推导函数名和类名，例如 `my_product` 生成 `my_product` 和 `MyProduct`。
  如需保留缩写可指定 `cpp_name`。允许精确原位时显式写 `"output_aliasing": "disjoint_or_exact_input"`。
- 自定义参数、混合类型或多输出用完整声明。不要把 `elementwise` 与 `rule`、参数或重载混用。
  口头语义及 `limits` 供人阅读，机器可检查的关系来自选定规则。

### 其他算子族也可以从已有定义开始

归约、矩阵乘、卷积、归一化、注意力和状态算子都可以直接从相近契约导出一份精简声明。
例如在仓库根目录执行以下命令，输出到终端，确认参数语义后另存为自己的 JSON。

```sh
python tools/generate_contracts.py --contract contracts/linear_algebra/matmul.json --compact
```

导出的文件独立可用。新增算子要修改 ID 并核对版本、重载、类型、语义与限制。
若导出时保留了 `cpp_name` 或 `functional_name`，也要改成自己的名称或移除以使用推导值。
如果只是实现同一个矩阵乘的另一种算法，直接添加实现文件即可。

```json
{
  "id": "example.matrix_product",
  "version": 1,
  "overload": "Tensor.Tensor.out",
  "signature": ["input", "other", {"write": "out"}],
  "attributes": [{"name": "full_fp32", "type": "bool", "default": false}],
  "rule": "matmul_v1",
  "dtypes": ["float32"],
  "semantics": "Compute a matrix product with broadcast batch dimensions.",
  "limits": "All extents positive. Output disjoint from both inputs."
}
```

- `signature` 按调用顺序列出张量。字符串表示只读，写出用 `{"write":"out"}`，原位更新用
  `{"readwrite":"state"}`。可选值、列表与主机参数分别写成 `{"read":"bias","optional":true}`、
  `{"read":"inputs","list":true}`、`{"read":"lengths","placement":"host"}`。
  这些写法只描述已有的对象协议，必须和所引用的规则接受的字段一致。
- 默认不带属性、允许任意设备、步长非负、输出不重叠。非默认别名、精度、标量类型、调用时参数及重载仍须明确声明。
  `signature`、完整 `tensors` 和 `elementwise` 三种写法互斥。
- 仓内声明以 `signature` 统一描述参数。省略 `rule` 时，固定查找与函数同名的第一版校验函数和头文件，缺失会报错。导出模板始终保留规则引用，便于改名复用。已发布的按值传参接口保留 `builtin` 的序列化身份，新算子无需使用。
- `rule` 复用同一套形状、精度及存储校验。一份规则头含多个函数时，可写
  `{"file":"gate_training_v1","function":"softplus"}`。头文件版本与规则版本不同、
  路径或命名空间不符合约定时保留完整引用。生成器不会根据算子名或框架推断计算语义。
- 新声明、已安装 SDK 中的完整声明、兼容桥、测试和调优都读取同一份展开结果。
  原始按值传参的早期声明保持原样。导出时逐项确认展开结果与原契约身份相同。

完整声明可写 `"rule": "unary_pointwise_v1"` 或完整引用。生成器在计算契约身份前
展开简写，已有长格式仍有效。采用规则简写时，文件 `infini/ops/rules/<name>_v<N>.h`
必须提供函数 `infini::ops::rules::<name><N>`。自定义符号或路径沿用完整的
`header`、`symbol`、`version`。只有出现现有规则不能表达的新关系时才新增规则头。

接着写首个实现和一份公共用例。普通类继承 `sdk::Implementation<Op>`，只需重写 `execute`。
实现支持的输入范围小于契约时，还要写静态 `supports`，例如第二份 Square 只接收连续 FP32。
工作区默认零，图捕获默认不安全。有准备资源、绑定限制或可以安全捕获时，才声明对应能力。
`square_elements<T>` 是示例的私有函数，改名、内联或换成厂商库调用都可以。
绑定完成后由调用方使用 `Plan::call` 或 `Plan::run`，不要求实现者再提供一个 `run`。

```cpp
#include <infini/ops/contracts/all.h>
using namespace infini::ops;
// 在持有 ctx、input 和 output 的函数中调用。
const Policy only{"example_native.cpu.arithmetic.square.impl_0002"};
current::square(ctx, input, output, {}, only);
auto plan = current::prepare_square(ctx, input, output, {}, only);
plan.call(ctx, {input, output});
```

按安装配方的 `--list-providers` 结果填写 ID。指定实现优先于调优表和默认策略。
不存在、类型不符或布局不支持时调用失败。只想检查资格，可用
`current::can_prepare_square(ctx, {input, output}, {}, only)`。旧接口保留已有数字槽位。
仓外仅装配到局部 Registry 的实现需通过该 Registry 指定，不能从全局入口访问。

仓内每份公开套件至少提供两个不同输入的手写正例和一个必测非法输入。正例覆盖基本公式以及能区分算法或布局的边界，如单元素轴、非连续行距、广播、负值或精度边界。只改名称、期望值、容差或只写输出的初值不增加正例覆盖。显式填写默认属性、连续步长或改用等价的压缩数据也不增加覆盖。自动换型产生的探测也不计入此下限。

非法输入放入 `cases` 或 `shared_cases`，标记 `"expect_reject": "contract"`，保持底层存储合法且足够大，输出及原地写入的期望值保持初值。只破坏该契约要求，例如指定不兼容的维度或重叠写入。合法但某个实现不支持的输入放入 `session_cases`，不能作为契约拒绝例。

只读 FP32 张量的显式 `values` 数组可用字符串 `"nan"`、`"+inf"`、`"-inf"` 检验浮点分类。其他类型、压缩填充值、期望输出与容差仍须有限。不要使用非标准 JSON 数字常量。

每个实现必须在所属契约下至少实际算对一条必测正例。新算子使用标准张量格式的 `cases`。
需要补充固定样例时可在同一文件增加 `shared_cases`，
使用相同的张量格式和必测条件，算子用例和期望值直接在源码中给出。适用范围有限的手写输入写入 `session_cases`。后者会尝试已注册实现及默认入口，拒绝的组合单列，通过的正例可以验证专用实现。所有基础用例仍须执行。加 `--dtype-coverage` 后，额外用可精确转换的输入
尝试契约声明的其他类型，实际结果仍与独立期望值比较。该模式只适用于标准张量用例。
已有低精度结果不能推断高精度结果。浮点和整数不互相派生，即使期望值看起来是整数，中间步骤也可能已经舍入。
跨整数和浮点类型、提精度、FP16 与 BF16 互转、涉及布尔或特殊状态时，需在同一份套件中提供专用用例。
`not_qualified` 表示没有执行该组合。用 `--case` 点名补充用例时，未运行即失败。
不可把探测通过当作所有混合类型组合的保证。正式承诺的类型应写入必测用例。

### 按工具链选择普通实现目录

在已配置对应 InfiniRT 的独立构建目录中，传入 `-DINFINIOPS_PLATFORM_PACKAGES=<入口>`。
仅需一个实现时，再传入 `-DINFINIOPS_FILES_<树名>=<族>/<契约>/impl_0001.<后缀>`。
路径相对于该工具链的 `ops/`。开发树会发现所有匹配的实现，精确选择可避免其他契约的依赖。

| 入口 | 树名 | 文件 | 编译环境 |
|---|---|---|---|
| `cpu/native/ops` | `cpu_native` | cc、cpp、cxx | C++17 |
| `nvidia/cuda/ops` | `nvidia_cuda` | cu | CMake CUDA 和对应 NVIDIA SDK |
| `ascend/aclnn/ops` | `ascend_aclnn` | cc、cpp、cxx | CANN 与已固定的 ACLNN 公共头，设置 `INFINIOPS_ASCEND_ACLNN_CANN` 和 `INFINIOPS_ASCEND_ACLNN_PINNED_OPS` 为绝对目录 |
| `cambricon/cnnl/ops` | `cambricon_cnnl` | cc、cpp、cxx | `NEUWARE_HOME` 下的 CNNL 和与 RT 匹配的 CNRT |
| `metax/maca/ops` | `metax_maca` | cc、cpp、cxx | CXX 选择 mxcc，使用 MACA 模式 |
| `hygon/dtk/ops` | `hygon_dtk` | cc、cpp、cxx | CXX 选择 DTK 的 nvcc，设置 `HYGON_DTK_CUDA_ROOT` 和 `INFINIOPS_HYGON_ARCH` |

新增实现不需要编辑 CMake 或清单。发行配方也可以直接选定实现文件，例如
`metax/maca/ops/arithmetic/mul_scalar/impl_0001.cc`。同一棵树里的精确选择自动取并集。
开发环境指定 `INFINIOPS_DISCOVER_PLATFORM` 时包含该平台所有树内实现。
稳定的调优 ID 可在类型上声明 `static std::string provider_id()`。普通实现自动获得路径生成的 ID。

## 接入 InfiniRT

包含 `<infini/ops/rt.h>`，每条执行流绑定一次 MemoryClient。框架持有 RT 张量和流。
在需要交接读写权限和流依赖时调用 read 和 write，返回的视图只在所有者存活时有效。

```cpp
auto ctx = infini::ops::make_context(client);
auto a = infini::ops::read(ctx, x);
auto b = infini::ops::read(ctx, y);
auto c = infini::ops::write(ctx, out);
infini::ops::functional::add(ctx, a, b, c);
```

工作区由同一 client 按需分配并由 WorkspaceLease 保活。捕获期间使用框架预留的工作区。
已经完成同流交接的框架可以直接传入 view()。复制和连续拼接使用 RT 的异步传输接口。

## 共享语义和发布保护

用参数表示能同时出现的性质。普通、分组、空洞和深度卷积都能通过 `Convolution` 的
`groups`、`dilation` 及权重形状表达。校验逻辑见 [公共卷积规则](../include/infini/ops/rules/convolution_v1.h)。
`Conv2d` 沿用自己的 FP32、四维限制，再调用相同规则。
[反向卷积](../include/infini/ops/rules/convolution_backward_v1.h) 复用正向几何并校验梯度。
公共契约间不要求 C++ 继承。共享计算可用纯函数或包私有模板；改变输出、状态、精度语义需单独声明。

`dtypes` 表达张量可能使用的类型集合。类型之间的关系由规则校验，如相同输入输出类型、
整型索引与浮点值、不同累加与输出精度。实现的 `supports` 只能收窄这个范围。
不要仅凭输入 dtype 推断混合类型输出；加速实现应在提交前拒绝不适用的组合。
完整目录的源码检查要求每个声明的存储类型至少出现于一个正例或派生探测中。
预期拒绝的调用不计入覆盖，设备是否实际支持相应组合由执行结果确认。
相同几何的不同 dtype 使用独立调优键。按 [部署说明](LEGACY-TUNING.md) 实测再选择。

完整仓库可运行以下命令，CI 采用同一检查。`--baseline` 校验历史迁移，
`--stable-baseline` 固定稳定提交及其展开后的公开声明摘要。摘要只覆盖该提交中的契约，
用于发现生成器对默认名称、参数和规则绑定的意外更改。
不在普通安装或裁剪构建中读取 Git 历史。新算子无需改基线或另写清单。

```sh
python3 -B tools/check_operator_catalog.py \
  --migrations-sha256 a7388deacd961e7e75fad426d1ad5bf99c58dfb2cb8aed44f3cf59b1fb97d66b \
  --baseline d54cefb13913a19218139134428b7704c70dd5b0 \
  --stable-baseline 7dba27f2775d535cecf949b664436176efa6ec34 \
    e072c683e5a1c58bbecc9fb838b3c9f81b1dfe66c952fe52b6068e24a5893add \
  --stable-baseline 392251fa598d8a27d8a388aacb163e0a0e616bef \
    a904a62e6ce00dc0ea1115921396ce623d5237362fd9a40e42d3e37d0a992c33 --output ../catalog
```

经审核的迁移以 `profiles/base/operator-migrations.json` 记录原始声明、目标声明与变更范围。
CI 固定该文件的 SHA256。原有测试的输入、预期与容差必须保留，绑定只允许按清单迁移。
普通套件可追加新用例。生成式套件的配方和展开内容摘要整体受保护。更新发布基线需单独审核。
规则实现、默认路由和图执行行为还要用相应配方的运行测试检查。
`operators.tsv` 和 `registrations.tsv` 记录源码关联，包依赖可能包含子算子。
实际已装配的实现用测试程序的 `--device <设备> --list-providers` 查询，列举不执行计算。
设备和输入支持还需实际调用或 `can_prepare` 检查。

## 1. 先确认公共语义

1. 在 `contracts/` 按数学语义找已有算子，优先复用契约及其 `suites/`。
2. 新契约写明稳定 ID、版本、重载、输入输出、dtype、shape、stride、别名、写入范围、
   状态和精度。复杂规则使用独立的纯校验函数。改变舍入、状态、别名或精度语义时，
   新增契约版本或语义入口，保留现有调用的行为。
3. 普通实现树自动选择同路径契约。需要单独选择声明时可传 `INFINIOPS_PUBLIC_CONTRACTS=<family>/<op>`。平台包可用
   `REQUIRES_CONTRACTS` 声明其依赖。公共 C++ 接口和套件调用由构建生成。

## 2. 实现只负责本平台的能力

- 在 `providers/<platform>/<implementation>/` 放实现。provider 声明真实支持域，
  用稳定 ID 注册。设备、库版本和布局要求由包或支持查询表达。
- 在准备阶段选择算法、校验元数据并确定 workspace。执行阶段按绑定的 stream
  提交，允许同一合法元数据下地址重绑。准备完成后避免重复资源准备或设备同步。
- 明确 stream、workspace、执行器和 Graph 的资源寿命。只有实际准备路径和底层实现
  能捕获时才声明 `capture_safe`。设备提交或写入状态后，把错误交给调用方处理。
- 多实现可并存，默认由配方显式配置。需要验证某个新实现时，在测试入口用
  `--provider` 精确选择。保持已发布配方的默认与受支持域。
- 自带内核、厂商库、DSL AOT 和组合实现使用同一 provider 接口。构建期 DSL 的
  工具链和产物归包管理。组合实现在提交前确定完整子计划、workspace 和捕获条件。
  可参考 [Triton AOT](../examples/external_triton_rms)、
  [组合归一化](../examples/external_composed_norm) 和
  [组合 Attention](../examples/external_composed_attention) 样例。

仓外包可各自提供 `contracts/`、`providers/` 和 `suites/`。源码聚合示例

```sh
cmake -S . -B build-provider -G Ninja \
  -DCMAKE_PREFIX_PATH=/path/to/pinned-infini-rt \
  -DINFINIOPS_PACKAGE_PATHS=/path/to/source-package \
  -DBUILD_TESTING=ON
cmake --build build-provider --parallel
ctest --test-dir build-provider --output-on-failure
```

只添加实现目录时可使用 `INFINIOPS_PROVIDER_PATHS`。已有平台包可用
`INFINIOPS_PLATFORM_PACKAGES` 选择。固定 SDK 和仓外包使用兼容工具链及 RT。

### 从已安装 SDK 增加一个实现

下面的程序使用宿主 SDK 的 Add。消费工程只需配置一次，后续可以在自动发现的
`providers/` 目录中增加文件。单文件接入方式如下。

```cmake
find_package(InfiniOps CONFIG REQUIRED COMPONENTS ProviderSDK)
add_executable(app main.cc)
infiniops_attach_provider(TARGET app SOURCE add_reverse.cc REQUIRES_CONTRACTS arithmetic/add)
```

```cpp
#include <infini/ops/local_providers.h>
#include <infini/ops/contracts/add.h>

// 在应用初始化时装配一次。调用方持有这个局部表。
infini::ops::sdk::Registry registry;
infini::ops::sdk::register_local_providers(registry);
registry.freeze();
// 用 registry.prepare<infini::ops::contracts::Add>(...) 生成可复用的计划。
```

可直接编译 [消费程序](../tests/provider_consumer) 或 [CUDA RMSNorm 包](../examples/external_cuda)。
用 `ROOT /path/to/pkg` 替代 `SOURCE ...` 时，默认发现包内 `providers/` 下的 C++ 文件。
涉及 CUDA、私有依赖或复杂构建时提供包内 `provider-package.cmake`，依赖在该入口声明。
CMake 3.19 起允许同目录多次 attach，结束配置时为每个目标装配一次。3.18 请在一次
SOURCE 中列出所有 C++ 文件，多个复杂包继续用 `infiniops_assemble_provider_packages`。
局部注册表不修改宿主 functional、兼容层和旧数字槽。指定 ID 不可用时报告失败。
多个实现有歧义时，在 freeze 之前明确默认项。

用相同的声明把实现挂到测试目标即可重用已安装用例。

```cmake
include("${InfiniOps_TESTING_MODULE}")
infiniops_add_test_runner(check_add RUNNERS cpu
  CONTRACTS "${InfiniOps_CONTRACT_DIR}/add.contract.json"
  SUITES "${InfiniOps_SUITE_DIR}/add.json")
infiniops_attach_provider(TARGET check_add SOURCE add_reverse.cc)
```

全局测试报告区分 provider 与 functional_default。局部测试报告区分 provider 与
local_default，后者使用局部 Registry 的默认策略并记录实际 ID。用
`check_add --provider external.cpu.add.reverse` 仅执行指定 ID。

### 需要发布新契约时

新契约随 `INFINIOPS_PACKAGE_PATHS` 聚合进 SDK。包内 `contracts/arithmetic/example_mul.json`
可由后续包用 `REQUIRES_CONTRACTS arithmetic/example_mul` 依赖。历史扁平文件按文件名
去掉 .json 后声明。自定义规则和它引入的公共头放在包内 `include/<包名>/`，
在包入口显式列出，例如 `PUBLIC_HEADERS acme/rule.h acme/detail.h`。私有 INCLUDE_DIRS
不随 SDK 发布。相同路径或相同契约身份冲突会中止生成。

安装目录中的 `share/InfiniOps/contract-index.json` 记录声明路径、身份、哈希、规则、
公开头及兼容选项。契约清单变化或已有旧 SDK 缺少索引时，请换一个干净安装前缀。
`providers.sha256` 记录装配的实现、辅助翻译单元及显式声明的私有输入。
在 `infiniops_add_provider_package` 中使用 `PRIVATE_HEADERS kernel.cuh ../common/layout.h`
可将这些文件纳入锁和重新配置依赖。路径相对于包的 `ROOT`，同名文件按目录区分。
该选项不会安装文件、增加头文件搜索路径或生成注册入口。构建工具不会自动发现全部间接依赖。
未声明私有输入时沿用原来的锁格式。冻结配方可将一份已审查的清单传入
`-DINFINIOPS_EXPECTED_PROVIDER_LOCK=/path/to/providers.sha256`，发现变更即中止。
公共规则、外部库及工具链仍需按产品单独锁定。
完整往返验证见 [安装后扩展测试](../tests/check_installed_extensions.py)。

## 3. 测试数据共用，执行资源由平台提供

1. 已有契约先跑原共享用例。新契约提供独立参考和典型、边界、错误用例。涉及 inplace、
   状态、非连续输入或整数时，补相应的写入范围、地址重绑或精确结果断言。
2. 选择实际 provider 和设备，核对设备、provider、契约及执行数。需要图能力时，
   补一次准备、捕获、重放和释放验证。拒绝、未运行和数值通过分别记录。
3. 运行 CPU 回归并用安装后的 SDK 构建仓外消费者。平台实现补受影响设备的共享套件。
   改动涉及默认路由、兼容协议或框架依赖时，再跑对应配方的框架回归。

普通实现树自动声明设备。迁入普通实现树的历史包沿用原有调优和测试选择，目录迁移不会改变发行配方。仓外手写 CMake 包如果未提供设备信息，混合配方需要用
`INFINIOPS_REQUIRED_TEST_SUITES` 指定设备和契约，例如 `cpu=conversion/cast`。
测试执行器的接入和命令行见 [共享测试入口](../testing/README.md)。
每次变更只重跑受影响的合同、实现及发布配方。


## 与 InfiniRT 交接张量

上层框架管理张量、存储和流。使用 `<infini/ops/rt.h>` 可从 RT 内存客户端建立执行上下文。
下面的 `client` 是当前执行流的 `infini::rt::MemoryClient`，输入和输出均为已分配的 RT 张量。

```cpp
namespace ops = infini::ops;
auto ctx = ops::make_context(client);
auto input = ops::read(ctx, src);
auto output = ops::write(ctx, dst);
```

读写交接时检查设备并向 RT 登记当前流。视图借用原张量，调用者保证原对象在使用期间有效。
支持该协议的实现通过 `ctx.acquire_workspace` 取得临时存储租约。跨流使用、捕获及回放期间的生命周期由上层和 RT 协调。
参照 [RT 内存测试](../tests/test_rt_memory_ops.cc) 检查只读存储和释放行为。
