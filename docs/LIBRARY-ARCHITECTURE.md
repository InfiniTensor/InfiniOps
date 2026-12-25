# InfiniOps 通用算子库架构

通用算子库以张量语义、输入输出约束和资源协议为边界。新增算子使用同一套
[定义、实现与测试契约](ADDING-OPERATORS.md)。框架适配由可选兼容层负责。
下文涉及旧产品的记录只用于追溯其兼容性，详见[历史计划](ARCHITECTURE.md)。

验收使用各设备的原生实现包和可选的 [ATen 实现包](ATEN-OPERATORS.md)。
逐一指定实现，检查独立参考值、输入布局、数据类型、输出选择、临时内存和
同步单次调用的耗时。比较新旧版本时使用同一设备、输入和误差容限。模型运行、
框架编排和服务性能由调用方单独验证。

设备实现可以按向量对齐、片上容量、指令支持和布局选择专用内核。选择条件只依赖
算子参数与设备能力。调用方名称、模型、样例编号和运行阶段不得参与派发。
历史契约标识符中的名称用于标识已发布的数学语义，不能作为识别调用方的依据。

## 1. 目录与依赖

```text
InfiniOps/
├── CMakeLists.txt                 # 产品选项、组件入口和发行组装
├── cmake/                         # 通用构建辅助、工具链一致性及 SDK 导出
├── cmake/platforms/               # 构建时的运行库身份声明，随 ProviderSDK 安装
├── contracts/<family>/            # 平台与框架无关的数学契约、类型和语义版本
├── suites/<family>/               # 共享输入、独立参考、错误和边界用例
├── include/infini/ops/            # 现代调用端公开头与源码 Provider SDK
├── src/                          # Registry、准备、执行、资源和通用规则
├── providers/
│   ├── cpu/ · nvidia/
│   ├── ascend/ · cambricon/ · metax/ · hygon/
│   ├── common/                    # 已证实可移植的私有计算、索引和布局代码
│   └── composed/                  # 在同一选择范围准备并执行子计划
├── legacy/                       # 旧头、签名映射、对象协议、适配目标及专项测试
├── profiles/                     # 交付选择和锁文件，按调用方或产品维护
│   └── infini_lm/                # 固定 InfiniLM 的契约集、配方、默认实现和依赖
├── bindings/python/              # 可选的生成式 Python API 和张量互操作
├── examples/                     # 可独立使用的接入样例
├── tests/                        # 共用执行器、单元和安装 SDK 消费测试
├── benchmarks/                   # 公开接口微基准，测量结果在仓外保存
└── tools/                        # 契约、注册、绑定和共享用例生成器
```

当前的构建边界由三层共同确定。平台层用 `infiniops_declare_cuda_runtime` 建立 RT 后端
与兼容运行库的关联。这里仅声明身份，选中包才启用工具链。实现包用 NAME 标识，
声明契约、源码和运行库要求。产品配方选择包、编译目标与默认实现。移动包可在
旧目录留下只含一个相对路径的 `provider-package.alias`，解析后按真实目录去重。
包名、实现 ID、契约 ID、硬件型号和旧数字槽分别管理。

同一设备类型的多型号目前通过编译目标、显式 provider ID 与支持检查区分。
NVIDIA 使用 CMAKE_CUDA_ARCHITECTURES。海光 DTK 使用 INFINIOPS_HYGON_ARCH，
默认保持 gfx936。选择新目标仍需实机验证。严格执行时继续验证设备、地址和支持域。
当前未启用按型号自动改变全局默认的策略。多卡隔离测试见
[设备选择协议](../tests/test_device_defaults.cc)，准备完成后替换策略的验证见
[选择快照测试](../tests/test_tuning_snapshot.cc)。

同一运行库下的型号差异由[设备描述](../include/infini/ops/experimental/device_target.h)和
[选择快照](../include/infini/ops/experimental/tuning_snapshot.h)处理。该入口可选，仍属实验接口。

1. 平台在初始化时提供设备类型和序号、运行库、架构、物理标识、上下文代次及特性。
   换卡或重建上下文时重取信息。若同架构不同型号有不同的适用范围，必须通过已核实的
   特性进一步限定。设备名字符串本身不构成支持证明。
2. 配方提供通过验证的实现顺序、镜像、工作区上界和捕获资格。安装后可读取
   `InfiniOps::ProviderSDK` 的 `INFINIOPS_PACKAGE_<包名>_CUDA_ARCHITECTURES`，
   它记录由 CMake CUDA 编译的包所用的目标属性。自定义工具链另行声明实际镜像。
   目标属性不能证明某个内核实际可用，也不能证明它支持捕获。
3. 以 `target.environment(部署标识)`、执行模式和预算创建 Scope。部署标识应包含已核对的
   SDK、依赖和策略身份。初始化阶段调用 `Builder::add_for_target`，只在原默认支持域内
   按顺序筛选并保存精确的元数据与属性。没有合格实现时返回原因，未加入新决策。
   发布方可保留原默认或终止该配方。准备阶段仍核对两边的支持域，显式 ID 优先。
4. 计划和图由调用者保活。实际捕获前检查计划的捕获能力与工作区，回放沿用原计划，
   不再匹配型号。更新只影响后续准备，未提交前可拒绝，提交后禁止换实现重试。

[双实现样例](../tests/sdk/extension_ab/target.cc)演示了发布、显式指定、恢复默认和新旧图共存。
固定 LM 和 Tensor 产品没有打开实验策略，仍由原配方选择。多平台共用机制不表示所有型号已实测。

算子族按语义归档，包括线性代数、逐元素、索引和搬运、规约、概率、归一化、
信号、视觉空间、稀疏、量化、序列和 Attention。为视觉、语音、推荐或科学计算
增加算子时继续用同一规则。模型专用融合可形成新的公开契约，也可由某配方选择
已有算子的组合实现。一个契约可以进入多个配方，通用 GEMM 和 Conv 的身份与
使用它们的模型无关。内置和仓外提供方遵守同一源包格式。

新增算子先确定数学语义所属的族，再确定设备后端和实现依赖。`providers/`
按设备后端归属，一个平台可以分别选装原生内核、厂商 BLAS/DNN、DSL AOT 和
第三方 ABI 实现。以 `nvidia`、`metax`、`hygon` 为平台名称；`CUDA`、`MACA`
和 `DTK` 记录为各包的实际编译和运行时要求。视觉、语音、推荐或科学计算可各自使用
`profiles/` 下的发行选择，跨模型复用同一份 GEMM 和 Convolution 契约。

仓内的通用声明和用例以 `contracts/`、`suites/` 为入口，发布组合以 `profiles/`
为入口。此前 `packages/lm/` 的内容已迁到对应目录。仓外源码包的目录规范独立保留，
同一外部包可提供契约、实现和共享用例中的任意部分，所依赖的契约由装配后的 SDK 提供。
模型拥有算子选择、张量布局和业务配置，公共库拥有可复用语义和实现。例如同一个
线性代数契约可以同时进入推理和图像配方，两个配方各自固定默认实现、实现依赖及需验收的形状。
仓内声明与用例必须采用相同的算子族路径。内置 CPU 配方从标准包选择 `arithmetic/add`。
其余契约由发布配方、`INFINIOPS_PUBLIC_CONTRACTS` 或已选实现包的
`REQUIRES_CONTRACTS` 引入。依赖使用 `linear_algebra/gemm_accumulate` 这类公共目录标识，
同时选择对应声明和共享用例。实现包无需另列同一算子的路径，也无需依赖另一实现包。
仓外包继续自动发现自身的声明和用例。发布配方可以另外选择需要暴露但暂无实现的契约。

| 接入场景 | 日常改动 |
| --- | --- |
| 现有平台为已声明算子增加实现 | 使用自动发现的源码包时增加一个实现文件。支持域由实现声明，共享测试复用。显式列源码或增加新工具链的包更新自身构建入口。发布默认变动时更新相应配方。 |
| 增加全新算子 | 增加公共契约、实现、共享用例。首次出现的语义规则可以增加一个公共规则工具；独立发行配方显式选择这个新契约。 |
| 接入新平台或新工具链 | 首次增加平台源码包、厂商依赖和构建配方，然后按已有声明逐个提供实现。跨库的流、Graph 和错误行为由平台验收覆盖。 |

迁入现有兼容发行的工作额外包括冻结签名与 slot 对照。通用新算子可只发布现代入口。

核心依赖 InfiniRT 与已选择的契约生成物。provider 依赖契约、Provider SDK 和本平台
私有库。legacy 依赖现代核心和旧发行映射。发行配方选择组件、必需实现和默认策略。
测试依赖被测 SDK 与用例。依赖沿这些方向流动，每个所选组件的直接依赖都应可审核。

```mermaid
flowchart TD
    Modern[现代 C++ 调用方] --> API[类型化函数和准备接口]
    Existing[旧框架和固定 InfiniLM] --> Legacy[legacy 兼容桥及旧选路]
    Contracts[公共契约] --> API
    API --> Engine[同一 Registry 和 Plan]
    Legacy --> Engine
    Engine --> Providers[所选原生、厂商库、DSL 或组合实现]
    Engine --> RT[InfiniRT 设备、流及资源]
    Providers --> RT
    Profiles[发行配方] -. 选择实现和默认值 .-> Providers
    Suites[共享用例] -. 验证契约和实现 .-> API
```

### CMake 拆分和裁剪

- 根入口只声明选项、进入独立组件并组装发行目标。核心、契约生成、legacy 和各平台
  provider 分别维护目标或包入口。平台入口在被选中后才探测工具链和厂商库。
  生成物全部进入构建目录。SDK 安装导出与私有对象目标分别维护。
- 关闭的目录可以从源码裁剪，最小产品持续实测配置、构建、安装和外部消费。
  显式启用的组件、平台或发行配方缺失必需输入时，在配置阶段报出缺项。
  所选契约的 SDK 共享用例仍随产品交付。测试和验收运行器可以单独省去。
  裁掉测试目录的源码在干净构建目录默认关闭 `BUILD_TESTING`，显式启用时提示补齐测试源码。
- InfiniTensor 配方的公开开关和互斥规则归 `profiles/infini_tensor/Options.cmake`。
  已有开关名称保持，根入口加载选项后仍按原顺序组装选中的配方。裁去整个配方目录时，
  现代 SDK 可以构建；显式启用该配方会在探测厂商库之前报告缺失。
  迁移前后的 47 组配置结果一致。昇腾固定 ATen 配方的 107 份编译、链接及生成输入
  逐项一致，隐藏设备后完成构建、安装与独立消费。

- 外部包通过一次路径或依赖选择加入。包级工具链、编译参数、头、库和 manifest
  归包维护。发布配方显式选择默认 provider，禁用的插件不会自动进入候选集合。
  当前 LM 继续聚合为原名 `libinfiniops.so` 和 `InfiniOps::infiniops`。
- 仓内包使用 `INFINIOPS_PLATFORM_PACKAGES` 选择，如 `ascend/aclnn/softmax`。
  路径相对于 `providers/`，各包的 `provider-package.cmake` 拥有实际构建规则。
  发行配方可以使用相同标识，仓外包继续通过 `INFINIOPS_PACKAGE_PATHS` 加入。
  两个入口引用同一目录时只加载一次。未选择的包可省去，明确选择的包缺失时配置失败。
  将源码包编进 SDK 时，显式公共依赖参与生成。针对已安装 SDK 编译源码包时，配置阶段
  检查其已发布的 `InfiniOps_PUBLIC_CONTRACTS`。客户端也可以用
  `find_package(InfiniOps CONFIG REQUIRED COMPONENTS Modern ProviderSDK)` 选择新 API，
  或要求 `Legacy` 确保制品携带旧接口。
- `INFINIOPS_CONTRACT_PROFILES` 选择一个或多个 `profiles/<name>/contracts.cmake`。
  这些文件只汇总公共路径。固定兼容配方自动选择 `infini_lm`。现代产品可独立选择
  同一清单，再按实际需要选装实现。安装的 SDK 提供所选清单和契约路径。
  声明可独立参与编译，支持查询反映实际装配的实现。
- 每个参与装配的目标提供明确的设备后端、编译器、运行时族和依赖身份。
  NVIDIA CUDA、沐曦 MACA、海光 DTK 分别编译和发行。
  即使某些头或符号同名，也要继续独立验证源码、ABI、实际加载库、精度、队列和图。

当前实现由 `contracts/CMakeLists.txt`、`suites/CMakeLists.txt`、
`src/CMakeLists.txt` 和 `providers/CMakeLists.txt` 分别拥有公共生成、核心和
提供方装配。安装导出由 `cmake/InstallSDK.cmake` 管理。测试入口
`tests/Tests.cmake` 由根入口按 `BUILD_TESTING` 加载。兼容专项由
`legacy/cmake/Tests.cmake` 管理，沿用兼容桥的编译属性和已有测试可执行文件路径。
同一个安装消费样例依据 SDK 的配置头验证纯现代和双接口产品。
固定 LM 的 NVIDIA 兼容装配在 `legacy/cmake/`，包括旧 CUDA 单元、
旧 FlashAttention 和 Marlin 对象目标。现代 NVIDIA provider 的构建入口
及共用的 FlashInfer 运行时仍由 `providers/nvidia/` 管理。兼容装配从
固定迁移源树读取旧实现。

裁剪源码可以继续使用 `BUILD_TESTING=ON`。通用包发现、运行时隔离和安装消费
检查继续执行。依赖特定 provider 源码的用例在对应模块被裁掉时登记跳过；
模块存在时，缺文件或依赖验证失败仍报错。

构建只在选中固定 LM 时进入 `profiles/infini_lm/Build.cmake`，由该入口拥有固定
适配选项和 CUDA 工具链加载。每份 SDK 由 `providers/` 生成自己的 Registry
初始化单元，顺序为选定的源码包、产品默认策略、配方的固定注册，最后冻结。通用
核心编译单元无需引用 LM 注册函数，legacy 源码由组件加入最终 SDK。原有板卡
配方可以继续使用原 CMake 变量。

仅用仓外提供方的现代 SDK 可以组合
`-DINFINIOPS_ENABLE_LEGACY=OFF -DINFINIOPS_ENABLE_BUILTIN_CPU=OFF`，通过
`INFINIOPS_PACKAGE_PATHS` 选择源码包；由包或发行配方声明其默认策略。固定兼容
发行保留现有内置 CPU 链路。关闭内置 CPU 后，只有显式需要 Add 的包或配方才会纳入
Add 声明和用例。公共声明和用例随所选契约安装，执行器由调用方或验收构建选用。

源码包按 `providers/<platform>/<integration>/<package>/` 组织。第二层用具体集成名称，
如 `native`、`aclnn`、`cnnl`、`bang`、`dtk` 或 DSL 名称。
第三层可承载一个算子，也可承载同一工具链下直接共享准备与提交资源的一组算子，
如 `ascend/aclnn/pointwise`。平台持有私有运行时、编译器、库 targets 及队列适配。
C ABI 调用使用同一源码包与类型化注册机制，C 头和 ABI 留在包内。
平台间共用的算法或模板放入显式私有目标，分别通过各平台编译器和实机验证。
国产 provider 按同样方式从平台目录或已选的试验包进入配方。逐个平台对照
拆分前后的编译闭包、设备域和旧入口。`legacy/providers/metax/extensions/` 下九个扩展包沿用 LM
兼容配方。迁移顺序是先分离平台的
工具链及库目标，再分离现代实现与旧 slot 注册。每批同时构建现代独立包和原兼容
配方，并验证各自的公开能力。仍被跨后端使用的原生源码先核对实际依赖，再抽取公共目标。

沐曦 Copy 的现代实现位于 `providers/metax/native/copy/`。它直接注册公开
`infini.copy@1:Tensor.out`，在准备阶段绑定形状和步长，执行阶段接受当前地址和流。
准备和执行预检均要求调用线程当前的 MACA 设备与 `Context` 中的设备一致。该检查由
平台 provider 提供，不切换调用线程的设备，也不改变公共 Copy 契约。
独立构建选择 `INFINIOPS_PLATFORM_PACKAGES=metax/native/copy`，
并用 `INFINIOPS_METAX_COPY_PINNED_OPS`
指定固定原生源码快照。包使用 InfiniRT 的 MACA 目标及同一固定设备内核。旧 slot 0
由 `legacy/providers/metax/copy.cc` 登记，两个入口的实际支持域按各自契约验收。
兼容配方显式传入共用的源码快照路径。现代 Copy 包独立检查自身配置输入，
不会读取兼容配方的 `PILOT_OLD_SOURCE` 变量。

沐曦原应用替换使用 `cmake -C profiles/infini_lm/metax-legacy.cmake` 初始化全新构建
目录。调用者提供 `mxcc`、InfiniRT、固定源码和 MACA/Torch/FlashAttention 依赖的
路径。该配方直接选择 `legacy/providers/metax/locked_native` 和
`legacy/providers/metax/linked_attention`，MACA 工具链校验由平台目录提供。
该配方可从移除 `examples/` 的源码树构建。保留该目录时，老包路径仍可转发到正式入口。
额外模型能力通过调用者
明确选择对应包进入扩展配方。`INFINIOPS_PLATFORM_PACKAGES` 预选的 Copy、Fill、
SiLU and Mul、Add 和 RMSNorm 目标会被兼容配方复用，Fill 和 SiLU and Mul
的旧适配器使用对应目标已经核验的源码闭包。

昇腾的 `providers/ascend/aclnn/fill/` 独立注册 Fill 的主机标量和设备标量重载，
沿用 ACLNN 的两段提交和固定描述符辅助代码。主机标量在 prepare 时绑定，
设备标量的地址和值在执行时绑定。该实现声明明确的流与 FP32 连续输出支持域，
设备图资格为 false。旧 slot 0 仍由原兼容包登记。兼容配方编入同一份实现，
统一链接该配方的 CANN 依赖。两种构建都使用同一份锁定的私有头文件闭包。
Fill 的现代计划与旧适配器共用标量存储、输出描述符和提交代码。旧适配器
维护原重载、原断言及准备时绑定标量的语义。

昇腾 `aclnn/pointwise/` 直接提供 Cast 和 Mul，共享 `aclnn/common/` 的
描述符、临时空间和锁定输入。CANN 产品可以同时选择多个源码包，运行库路径须
解析到同一组文件。兼容配方从 `legacy/providers/ascend/` 组装 Fill、Cast、
Mul 的旧注册。Cast 和 Mul 的描述符准备、workspace 查询与提交在平台包内共享。
旧入口的可重绑 executor 生命周期保留在兼容组件。现代计划复用形状、类型及描述符，
每次提交使用独立 ACLNN executor。捕获资格按各入口的原支持域保持。

昇腾 `aclnn/embedding/` 可单独选择 `indexing/embedding`。描述符、workspace 和
绑定当前地址的 ACLNN 提交共用。旧入口的三个重载保存在
`legacy/providers/ascend/`，沿用固定提交 `1ca4777` 的
`src/native/ascend/ops/embedding/kernel.h` 中的准备、重绑和可选 renorm 语义。
现代入口以明确的流和连续布局提供 FP32、FP16、BF16 gather，支持 int32、int64
索引。现代资格保留对 renorm 的拒绝。两个入口的设备图资格继续为 false。

昇腾 `aclnn/flash_attn_with_kvcache/` 可独立选择 `attention/attention_with_kv_cache`。
现代 Plan 绑定原 CANN context 和 stream，提供连续 FP16 单 token 的稠密及分页
缓存读取，支持隐式全长和 int32 设备长度。分页已验证 256 和 512 token 块。
现代入口在原 stream 合并读取索引，检查长度边界和实际使用的页号后提交。旧接口在
`legacy/providers/ascend/` 保留 slot 0 的三个重载、标量或设备长度、分页和对象
重放协议。两种入口共用 ACLNN V4 的描述符绑定、workspace 查询和提交，捕获
资格均为 false。

昇腾 `aclnn/rotary_embedding/` 可独立选择 `position/rotary_embedding`。包固定
CANN 8.2 声明和 libopapi 指纹，通过同一套 BSND 描述符与提交代码运行现代 Plan
及旧 slot 0。现代入口以未绑定地址的描述符准备独占 executor，从原 stream 读取
实时缓存并在提交前检查位置。兼容对象按原协议构造快照，cache 地址变化时刷新。
两种入口均走 eager，原冻结配方可按原开关选择 RoPE 兼容入口。

昇腾 `aclnn/cat/` 可独立选择 `movement/cat`。共享实现准备固定的拼接轴和
ACLNN 张量列表，并按准备顺序更新每个元素的地址。列表拥有其输入描述符，析构沿用
CANN 的列表所有权。旧 `Cat` 继续使用原 slot 0 和原构造资格；现代 Plan 校验
元素数、顺序及各自的形状和步长。独立包验证连续 FP32、FP16、BF16，设备图资格为
false。复用和列表销毁规则参考 [CANN 张量列表接口](https://www.hiascend.com/doc_center/source/en/canncommercial/850/API/aolapi/operatorlist_00020.html)。

昇腾 `aclnn/copy/` 可独立选择 `movement/copy`。现代 Plan 和
`legacy/providers/ascend/copy.cc` 共享广播描述符、workspace 查询和提交，每次调用
取得新的 ACLNN executor。旧适配器只登记原 slot 0，现代实现只登记公共契约。
独立安装和双接口安装均通过 FP32、FP16、BF16 实机验证。FP32 复用了 NVIDIA 的
共享用例，覆盖带步长的广播、标量、空输出和地址重绑。设备图资格为 false。

昇腾 `aclnn/add/` 可以单独选装。现代 Plan 和旧 slot 0 复用 Add 的标量、
张量描述符和提交逻辑。现代 Plan 从元数据准备可重复执行器，在原 stream 上绑定
当前地址并提交，由 Plan 负责执行器清理。旧适配器沿用固定版的两个重载和提交路径。
调用方需提供属于当前 CANN context 的流，并使 context 和流保持有效。现代 Plan
在提交前核对准备时的 context，释放执行器后恢复调用方的 context。CANN 8.2.RC1
实机复测覆盖同卡不同 context、错误调用后的正常重放，以及两套接口在同进程交替提交。
设备图资格为 false。

昇腾双接口 SDK 通过兼容配方引用独立 ACLNN 包的对象目标。显式选装和随配方默认
选装复用同一个目标，已选包只编译和注册一次。包的 ACLNN 链接库通过实际文件身份
检查确保来自同一套 CANN。`profiles/infini_lm/ascend-legacy.cmake` 以原 17-family
SDK 为兼容基线。选择 CANN 8.2 分页扩展时，现代分页契约保持可用，旧 R/W KV 和
变长 Attention 分派仍按原 SDK 的支持范围返回。

可选 CANN 8.2 分页分为 `ascend/ascendc/reshape_and_cache_flash` 和
`ascend/aclnn/flash_attn_varlen_func` 两个独立包。AscendC 包编译固定 KV 内核并持有
launcher，ACLNN 包持有 BSH 描述符、序列重排、scratch 和厂商提交。各自的现代 Plan
直接登记到公共 Registry。可选旧适配器复用同一提交函数，通过原重载和 slot 接入。
固定配方默认关闭扩展，显式启用现代分页时保留原旧接口的可用性。两种 Plan 仍声明
`capture_safe=false`，其中 BSH 在请求流上同步读取前缀长度。
可选旧 KV 对象重放先验证实时张量与已准备的几何参数和 dtype，再使用本次绑定的地址及流。
旧 BSH 对象在提交前复核本次执行选项及支持域，合法的双向跨重载执行保留。

昇腾 `aclnn/softmax/` 可独立选择 `reduction/softmax`。平台包持有描述符准备、
workspace 查询和 ACLNN 提交。现代 Plan 复用描述符元数据，每次执行用单次 executor，
支持显式流上的连续、非空 FP32 输入和独立输出。旧 slot 0 保留 repeatable executor、
原地输出及 FP32、FP16、BF16 路径，适配代码位于 `legacy/providers/ascend/`。
固定 LM 静态 Attention 的掩码场景通过旧原地入口执行。两种入口的设备图资格为 false。

寒武纪 `providers/cambricon/bang/argmax/` 直接注册 Argmax，并通过与 InfiniRT
一致的 CNRT 头和运行库提交 BANG 内核。可独立选择该包及
`INFINIOPS_PUBLIC_CONTRACTS=reduction/argmax`，用
`INFINIOPS_CAMBRICON_ARGMAX_PINNED_OPS` 指定固定源码。包验证原内核字节，
在构建目录提供精简启动声明。兼容配方从 `legacy/providers/cambricon/` 加入
旧 slot 0，新旧入口共用支持判断和提交。旧准备对象继续执行原元数据检查。

寒武纪 `providers/cambricon/cnnl/softmax/` 独立提供 `reduction/softmax`。
现代 Plan 与 `legacy/providers/cambricon/softmax.cc` 共用 CNNL 描述符准备和提交，
保留 FP32、FP16、BF16 及填充布局所需的 staging。现代契约要求输入输出分离，旧
slot 0 继续支持原地调用。包使用 InfiniRT 解析到的 CNRT。两套入口的设备图资格为
false，共享用例在不同队列重绑地址并检查输出护栏。

### 平台能力分项记录

沐曦 Triu/Tril 的现代实现由 `metax/maca/triangular` 选装。包通过
`InfiniRT::BackendRuntime` 绑定 MACA，用 `mxcc` 编译。它依赖
`providers/common/triangular` 的索引元数据和设备模板。原沐曦试验包复用同一份
MACA 提交逻辑，继续维护原试验配方的旧 slot。海光试验包只复用公共设备模板，
由 DTK 工具链分别编译和提交。两类设备实现仍须各自验证 Graph 资格。

每个平台包和发布配方记录编译支持、链接闭包、运行库与端到端验证。设备包可以
按条件声明支持 CUDA 风格源码、特定库源码、二进制符号或 Graph 操作。用编译探针、
导入目标属性、固定二进制清单及实机结果分别核验。每项结果限定编译器、环境、
设备型号、算子实现、dtype/layout、执行模式及测试点。内核共享需要验证子组大小、
向量对齐、边界掩码和累加语义；调用方 stream 的归属和生命周期由平台私有 adapter 验证。

平台目录固定以设备后端命名。设备语义可移植的算法和头放在 `providers/common/`，
每个平台通过自己的 target 编译。设备内建函数、原生队列、厂商库查找和补丁归使用它们的
平台包。同一平台可以同时选择手写内核、厂商库与 DSL 产物，并声明相同的设备后端及实际
运行时。MACA、DTK 和 NVIDIA CUDA 之间分别验证四项能力。
海光的 DTK 文件归属校验位于 `providers/hygon/dtk/Runtime.cmake`，由原生和链接
Attention 试验配方复用。融合 SiLU 由 `hygon/dtk/silu_and_mul` 独立选装，兼容
配方保留旧 slot 0，适配器位于 `legacy/providers/hygon/`。它与
`metax/maca/silu_and_mul` 共用私有的张量元数据准备和 CUDA 风格发射模板，各包
锁定自己的原生头文件、编译参数和运行时来源。海光其余旧路由继续由试验包装配，
后续分批迁移并完成实机验收。

海光的 Triu、Tril 可单独选装 `hygon/dtk/triangular`。两个算子复用公共契约、
掩码元数据与设备内核。DTK 包管理流、发射和设备错误，旧 slot 0 适配器只在静态
Attention 兼容配方选择共享掩码时加入。纯现代构建能够物理裁除旧接口源码。
设备捕获资格仍需海光实机验证。

海光 RMSNorm 也可通过 `hygon/dtk/rms_norm` 显式选装。现代 Plan 使用固定
设备内核与共用提交组件，保留此前已登记的 FP32、输出不重叠及发射范围限制。
两条旧重载保留原对象执行路径和 slot 0，绑定在 `legacy/providers/hygon/`。
海光 Add 可显式选装 `hygon/dtk/add`，复用 CUDA 风格的广播元数据和
冻结内核。既有兼容配方的 Add slot 0 保留其原始实现与重载。现代 Plan 使用同一
设备内核，继续核对 FP32、输出别名和设备发射范围。

三种组合的注册生成均已验证。纯现代 SDK 可同时装配 Add、RMSNorm、Triu 和
Tril。严格双接口配方只加入 Add、RMSNorm 的旧适配。静态 Attention 扩展配方
在明确启用后才加入 Triu、Tril 的旧适配。每个注册入口只出现一次。

NVIDIA 源码包按各自的固定清单校验内核字节。默认根据
`providers/common/pinned/1ca4777.inputs` 从标准包读取对应源码，只暂存本包锁定的输入。裁剪源码树可以用各包的
`INFINIOPS_NVIDIA_*_PINNED_OPS` 变量提供独立副本，校验规则相同。
例如，NVIDIA 融合 SiLU 可以单独选择 `nvidia/cuda/silu_and_mul`，
其镜像覆盖变量为 `INFINIOPS_NVIDIA_SILU_PINNED_OPS`。包用 NVCC 编译与沐曦、
海光共用的私有准备和发射模板。现代 Plan 准备时上传非连续布局的元数据，
捕获时只提交已准备的内核。A100 的安装消费者已验证带 stride 用例的地址重绑、
设备图重放和空输出。当前固定 LM 配方继续通过其旧 slot 0 进入归档制品；
独立包的实机结果已用该制品的现代注册作对照。固定 LM 构建可显式启用
`INFINIOPS_LM_DIRECT_NVIDIA_SILU` 验证两类入口分开登记。现代注册保留配方
原实现 ID，旧 slot 0 的适配位于 `legacy/providers/nvidia/`。默认配方在
这项变更完成正式 A/B 前继续使用当前注册方式。

CPU 融合 SiLU 由 `cpu/native/silu_and_mul` 独立选装。兼容配方由
`INFINIOPS_LM_DIRECT_CPU_SILU` 显式启用，保留原实现 ID 和旧 slot 0。
旧适配器位于 `legacy/providers/cpu/`，与现代 Plan 共用同一计算函数。
两条路径从安装后的 SDK 读取同一份用例，纯现代构建可以物理省去旧适配目录。

固定 LM 验证构建可设置 `INFINIOPS_LM_USE_MIGRATED_PROVIDERS=ON`，
一次选入已启用后端的迁移路由。CPU 配方只选入 CPU 路由，NVIDIA 配方
同时启用 CPU 和 NVIDIA 路由。该选项默认关闭。单独验证某项迁移时使用
相应的 `INFINIOPS_LM_DIRECT_*` 选项。

CPU Add 的独立包为 `cpu/native/add`。它与 CPU Mul 共用私有
广播布局准备，现代和兼容入口共用 Add 提交。固定配方的旧 slot 0
兼容适配位于 `legacy/providers/cpu/`，保留两个重载的执行语义。
共享验收消费端支持用 `INFINIOPS_VALIDATION_SUITE_DIR` 为多个已安装
SDK 选用同一版测试数据。

`cpu/native/relu` 和 `cpu/native/silu` 是独立的单输入激活包，
共用私有的一元张量布局。ReLU 的执行根据实时地址决定是否对输入做
快照。SiLU 沿用原 FP64 指数计算和目标计算 dtype 下的乘法。
两者的兼容适配器留在 `legacy/providers/cpu/`。

CPU Cat 由 `cpu/native/cat` 独立提供，兼容适配器与现代 Plan 共用
张量列表复制提交。固定旧对象在准备时绑定轴。Cat 公共用例集同时
用于 CPU 和 NVIDIA。测试组件共用输入数据和结果校验，主机直接
构造视图，CUDA 消费端提供设备存储与同步。

`cpu/native/embedding` 提供连续查表。现代接口与三种固定旧重载
共用布局检查及两阶段提交，先解析全体索引再写入结果。
`cpu/native/rms_norm` 提供 CPU 同 dtype 的 FP32 归约。两套接口
都按准备时的行步长执行。固定旧重载保留各自的 epsilon 绑定规则，
合并对象存储沿用 `INFINIOPS_LM_FUSED_RMS`。

`cpu/native/gemm` 和 `cpu/native/separate_table_rope` 都独立选择。
GEMM 以原 CPU FP32 累加语义执行，保持其旧参数协议。SeparateTableRoPE
保留固定版本的半精度转换和位置检查。两者的现代入口和旧适配均调用包内
提交函数，CPU 与 NVIDIA 的 SeparateTableRoPE 可消费同一公共用例。

`cpu/native/row_l2_normalize` 延续同一边界。现代 Plan 持有行列数，执行时绑定
张量地址。兼容适配持有旧签名所需的元数据和 epsilon，负责旧协议的逐位检查。
两个入口共用计算并保留原位输出及部分重叠规则。作为固定 LM 配方的独立
验证选项，`INFINIOPS_LM_DIRECT_CPU_ROW_L2` 保留原现代实现 ID 和旧 slot 0。

`nvidia/cuda/add` 以冻结 CUDA 内核独立选装。`INFINIOPS_LM_DIRECT_NVIDIA_ADD`
启用同一提交代码的旧双重载适配，适配器位于 `legacy/providers/nvidia/`。
广播和 stride 元数据在准备时上传，执行从 Context 取 stream，旧入口继续遵循
既有 Handle 协议。现代 NVIDIA 实现明确要求输出独立于输入存储。

| 能力 | 最小验收 |
| --- | --- |
| 源码 | 所选编译器完成代表内核和边界模板的编译，原生与 CUDA 风格写法分别记录。 |
| 链接 | 校验实际依赖、导出符号及 ABI，运行库能在独立安装前缀加载。 |
| 执行 | 实机验证数学结果、错误语义、异步队列和临时资源生命周期。 |
| Graph | 验证同一捕获域、重放和地址重绑，保留每个 Plan 的支持条件及拒绝用例。 |

## 2. 公共接口

寒武纪 `cambricon/bang/fill` 从公共目录选入 Fill 的两个标量重载。单独构建时由
`INFINIOPS_CAMBRICON_FILL_PINNED_OPS` 提供固定 BANG 源码，包校验后仅暂存设备
翻译单元和两个私有辅助头。现代 Plan 与旧适配器从各自的对象持有布局元数据，
共用 BANG 提交。现代 Plan 使用调用方临时空间。旧适配器继续接收逐次标量参数，
并保留缺省临时空间的原路径。设备标量和输出指针每次提交可以改变。

寒武纪 KV 写入包和 Fill 共用固定 BANG 源码的校验和构建规则。KV 包本身只需要
InfiniRT、CNRT 和所选工具链。在纯现代 SDK 分别验证单独选装 KV，以及与
CNNL Copy 共同选装的设备图诊断。图持有显式 CNRT 队列及准备后的资源，重放
读取同一地址上的新数据和槽位。生产路由继续读取提供方声明的捕获资格。

寒武纪 Embedding 包用 CNNL 完成连续布局的查表，并将校验过的 BANG
设备翻译单元编进同一包。BANG 负责非连续布局及 `max_norm` 更新命中权重
行，跨库执行统一使用传入的 CNRT 队列。私有的固定 dtype 模板仅编入 BANG
源文件闭包。旧三个重载经由同一提交组件，现代接口通过显式张量及属性表达其语义。

### 与现有库的对照和设计取舍

| 参考接口 | 需要覆盖的真实语义 | InfiniOps 的落点 |
| --- | --- | --- |
| ATen | 同名重载、Tensor/Scalar、可选与列表输入、多输出、`out`、就地写入和别名 | 契约包含语义身份、重载和参数角色，生成类型化包装。框架的 Autograd、自动类型转换和功能化由调用方集成层负责。 |
| BLAS 与 cuBLASLt | GEMM 转置、批类型、alpha/beta、矩阵布局、累加精度、描述符、算法和临时空间 | 从张量视图得到可推导的布局信息，显式表达数学选项。算法与原生句柄由 provider 准备并绑定。 |
| oneDNN | 描述符与执行分离、用户临时内存、布局重排、执行流、训练阶段间需要保留的数据 | 分开表示准备资源、单次 scratch 和显式可跨调用的产物或状态。昂贵的布局转换由准备产物或明确选项表达。 |
| 昇腾 ACLNN | 两段式 workspace 查询和 executor，部分 executor 可安全重用 | `prepare` 负责资源准备，适配器按实现版本记录执行器复用、线程上下文及销毁条件。 |
| 寒武纪 CNNL/MLU-OPS | 设备句柄、绑定队列、描述符、workspace 查询和异步提交 | 私有平台包维护句柄及队列归属。复用必须覆盖设备、context、queue、完成事件和并发条件。 |
| 沐曦 MACA、海光 DTK | 独立的编译器和运行时，CUDA 风格源码与原生库可以在同一平台配方出现 | 共享能证明兼容的源代码。每家平台分别提供工具链、布局和支持判定，分别验证库实际来源和混合图。 |

[ATen 原生算子约定](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/README.md) ·
[Netlib DGEMM](https://www.netlib.org/lapack/explore-html/d7/d2b/dgemm_8f_source.html) ·
[cuBLAS 12.9](https://docs.nvidia.com/cuda/archive/12.9.0/cublas/index.html) ·
[oneDNN 内存与执行](https://uxlfoundation.github.io/oneDNN/v3.10/dev_guide_basic_concepts.html) ·
[oneDNN 跨阶段 workspace](https://uxlfoundation.github.io/oneDNN/dev_guide_inference_and_training_aspects.html)

cuDNN 的执行计划和执行时张量绑定有独立生命周期。oneDNN 的用户 scratchpad
在并发任务之间需要隔离。InfiniOps 将计划持有的资源、每次提交占用的临时空间和
调用方需要留存的模型状态分别定义。计划允许的并发、流归属和地址更新由实际
provider 的准备结果及实测确定。
[cuDNN Graph 接口](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.0/api/cudnn-graph-library.html) ·
[oneDNN scratchpad](https://uxlfoundation.github.io/oneDNN/dev_guide_attributes_scratchpad.html)

对只使用一个或几个算子的调用方，优先包含对应的
`<infini/ops/contracts/<name>.h>`。全量 `functional.h` 适合样例或确实需要全量
声明的调用单位。发布版应把公开 C++ 调用签名、Provider SDK 源码协议、CMake
组件及 Graph 支持分别记录。增加设备 provider 通常只扩大该配方的能力表。

[昇腾 ACLNN 两段提交及执行器重绑](https://www.hiascend.com/doc_center/source/en/canncommercial/850/API/aolapi/operatorlist_00041.html) ·
[寒武纪队列与句柄](https://github.com/Cambricon/mlu-ops/blob/master/docs/user_guide/4_concept/handle.rst) ·
[沐曦编译器与运行时开发接口](https://developer.metax-tech.com/doc) ·
[海光 DTK 开发资料](https://developer.sourcefind.cn/) ·
[已验证的软件栈边界](ARCHITECTURE.md#81-nvidia沐曦与海光的-cuda-风格源码复用)

### 调用、能力查询和准备

普通 C++ 调用走类型化函数，重复执行或 Graph 使用准备好的计划。下面使用
现有生成的调用接口，具体参数和版本由公共契约定义。

```cpp
namespace ops = infini::ops::functional;

ops::add(context, a, b, out);
ops::gemm(context, a, b, out, options);

const auto supported = ops::can_prepare_gemm(context, {a, b, out}, options);
auto plan = ops::prepare_gemm(context, a, b, out, options);
plan.call(context, {next_a, next_b, next_out});
```

- `Context` 显式提供设备、流及临时资源服务。调用者控制同步、设备搬运和输出分配。
  普通函数保留类型化输出参数，Python 可在上层分配和返回输出，并提供关键字
  `out=` 与显式执行上下文。Python 经同一生成契约与 Registry，互操作须遵守设备
  和流的交接约定。
- 语义参数只表达计算定义。精度、确定性等可观测要求须清楚规定并纳入选择；
  provider ID、临时内存上限和可选实现策略进入调用选项或发布配方。
  旧数字实现索引只在兼容映射内使用。
- 元数据描述准备所需的 shape、dtype、layout、stride、设备、别名约束和固定属性。
  执行提交实时地址与被契约声明为动态的标量，RNG、KV、循环保留状态和索引输出
  以类型化输入输出表示。每次执行的地址、KV 内容和 RNG 计数不会变成缓存键。
- `can_prepare_*` 校验契约和所选实现的支持域，并带回拒绝原因。它不调用 Plan 构造、
  不提交工作，也不推进状态。资源分配和准备结果由 `prepare` 确认。已准备 Plan
  拥有资源和选定实现，运行失败携带可诊断信息。任何有副作用的
  提交只能按约定向上报错，组合或外部实现不得换另一个实现重跑。
- 常用入口与高级入口共享语义和支持域。低级权限如执行器重绑、厂商算法、捕获条件
  归 provider 或显式扩展。输出张量的读写、别名、布局、整型和量化结果必须有公共规则。

### 区分相似算子与重载

同一语义允许多个提供方。参数形式不同但语义等价时，可产生多个类型化重载，映射
到共享规则。不同数学行为用可检验的契约表达。例如固定 LM 的 `infini.gemm@1`
覆盖覆写输出与既有精度语义。同一算子族的 `Matrix.Matrix.accumulate.out` 使用
`gemm_accumulate` 生成名，公开 FP32 的 alpha、beta、转置和批处理。输出声明为
读写，beta 为零时不读旧输出，alpha 为零时不读乘数。准备对象固定属性和布局，
每次调用绑定当次地址。已有 CPU 可选包与已安装 SDK 样例验证这两种重载独立演进。
普通 `matmul` 另外规定向量、批广播及类型约束。带权重打包、
稀疏格式、训练保留状态的接口需要显式产物或格式语义。一次厂商库调用可以作为
多个契约的底层实现，共享支持判定以各契约的完整语义为前提。

公共契约的身份由 ID、版本、重载键组成。稳定版发布需冻结已发布签名与默认值、
数学规则、错误分类和生成头路径。改变既有行为时增加版本，使用独立的生成类型和
函数名。默认名称表示最通用的稳定语义，特殊限制和额外策略用可读的后缀表达。
`Add` 提供跨设备多类型接口。旧的 CPU 单精度限制仅在 Legacy 入口校验。
`current` 和 `functional` 始终共用同一个函数。裁剪后缺失的声明不再导出，
也不让已有名称指向另一份契约。已有契约改名时用 `published_names` 还原历史指纹中的绑定名称和与绑定同名的规则函数名，
新算子不用填写此字段。改变参数或语义仍需新身份。

本次调整涉及开发期的类型化 API。已有客户端按使用的语义更换头文件、类型名和函数名后重新编译，
再重新构建依赖这些类型的外部实现包。Legacy 的 `infini::ops::Add` 和数字槽位保持原样。

| 原类型 | 现类型 | 选择依据 |
| --- | --- | --- |
| AddV2 / Add | Add | 统一处理 CPU 单精度、其他数值类型、广播、alpha 与合法原位操作。 |
| ArgmaxNumeric / Argmax | Argmax | 输入类型由实现声明，索引始终为 int64。 |
| `infini.silu_and_mul_staged@1`，早期 SiluAndMulStaged、其后 SiluAndMulStagedFp16 | SiluAndMulStagedSigmoid | 先求 sigmoid 近似再乘 gate，按原 FP16 规则舍入。 |
| `infini.silu_and_mul_staged@2`，早期 SiluAndMulStagedV2、其后 SiluAndMulStaged | SiluAndMulStaged | 按除法计算并舍入到存储类型。迁移时先核对契约键，同名旧类型可能对应上一行。 |
| GemmV2 / GemmWithReductionPolicy | Gemm | 在属性末尾设置降精度归约及 split-K 许可。省略时沿用原策略，未支持该选项的实现拒绝请求。原 cuBLAS 独立包已并入 `nvidia/cublas/gemm`。 |
| BatchNormBackwardV2 / BatchNormBackwardWithEpsilon | BatchNormBackward | epsilon 为可选属性。调用方传入与前向一致的值，需要它的实现检查支持范围，缺失时拒绝。CUDA 与 cuDNN 共存时默认沿用 CUDA，要求 cuDNN 路径时显式指定实现。 |
| SoftmaxCast | Softmax | 输出类型指定转换目标。类型不同的调用只由支持先转换再归一化的实现接收。 |
| FlashAttnWithKvcacheV2 | PagedCausalDecode | 仅分页因果解码，通用接口还支持追加等操作。 |
| FlashAttnVarlenFuncV2 | PagedCausalPrefill | 固定分页因果预填充路径，其他变长场景仍由原通用接口处理。 |
| ReshapeAndCacheFlashV2 | WritePagedKv | 描述分页缓存写入，保留独立键值宽度等约束。 |

C++ 源码兼容和
C++ ABI 分开约定，Provider SDK 先按匹配工具链源码重编，长期二进制互操作如有需要
另定义版本化 C 入口。发布时运行历史客户端重编、契约及生成清单差异、数值及
拒绝域回归。

同一发布配方的候选构建传入 `INFINIOPS_PREVIOUS_CONTRACT_CATALOG`，指向上一兼容
SDK 的 `share/InfiniOps/contracts`。生成前按 ID、版本和重载对照已安装声明，拒绝
缺失或默认值、参数、别名与其他声明内容的变化，允许新增契约及显式新版本。
该构建关口核对声明内容。规则函数、执行结果、旧客户端重编和平台支持范围仍由
相应测试和发布配方验证。

冻结调用方接口时，公开承诺集中在单算子生成头、`Context`、类型化函数及 Plan
的执行与资源查询。Provider SDK 单独记录它支持的注册、准备、提交和构建协议。
当前生成头仍包含 Provider SDK，后续拆分头文件时要用已安装 SDK 的历史客户端和
外部实现包同时回归。形状推导、输出分配、设备同步和 Python 框架张量互操作分别由
显式规则或绑定层提供。C++ 计算契约保留清楚的写入、别名和执行语义。

接口冻结要覆盖不同用法。逐元素至少验证 Add 的广播、alias 和版本共存，线性代数
区分覆写 GEMM、读取原输出的累加和含向量或广播的 Matmul；空间算子验证带可选
bias 的卷积及多输出，索引算子验证值与索引的 dtype 约束。有状态算子使用显式 KV
或 RNG 参数、用命名 `Args` 传递长参数列表。量化用命名格式、独立权重准备和
执行契约，Marlin 已有布局继续记录为具体格式。稳定签名的验收覆盖各类调用、
错误阶段及 Graph 重放，按证据冻结首批接口。

发布时分别约定调用方 API、源码 Provider SDK 和旧兼容入口。调用方 API 固定契约
版本、生成头、类型化签名、默认值和行为。源码 Provider SDK 固定源码接入协议，
按发行工具链和 InfiniRT 配套重编。旧兼容入口按固定旧产品比较头路径、重载、
能力查询、资源协议和行为。已生成的契约可以参与固定 LM 的对照验证，逐个通过
跨平台正负例、外部消费者、生命周期和版本共存检查后再纳入稳定版承诺。对应
厂商算法和可支持的设备、布局、dtype 域按发布配方声明，公共契约版本无需随每次
硬件扩展递增。

## 3. Legacy 组件及删除条件

旧接口的公开头、配置、对象协议、冻结输入、签名/slot 映射和构建入口已归入根
`legacy/`。启用后保持安装路径，包括 `<infini/ops.h>`。兼容版与现代版
可在同一制品共用一个 Registry。普通新 provider 通过现代 SDK 接入；旧迁移的
授权注册与性能优化留在私有适配路径。两类入口共享实现和资源，保留各自的选路、
检查和失败语义。兼容声明、旧 Dispatcher 和固定原生对象注册生成器归入
`legacy/tools/`。专项测试跟随 `legacy/tests/`，公共语义用例留在 `suites/`。
固定 LM 的旧签名适配、资格检查、覆盖清单和生成配方归 `legacy/lm/adapters/`。
固定来源按算子包归属，`pinned/` 中保留与冻结实现有差异的旧变体。需单独编译的冻结
翻译单元用 `.in` 后缀避免包自动发现时重复编译。原始来源名与现路径的对应关系分为
共享输入和 `profiles/infini_lm/inputs/compatibility.inputs` 两组，后者仅供兼容配方使用。
配置时按原 stack.lock.json 核对字节，按冻结声明与类型特化推导能力和注册槽位，
在构建目录生成固定包含路径和清单，清单必须与原 Graph 审计摘要完全相符。
直接适配器从生成头取得原设备、ID、首个重载和槽位，额外重载和特殊对象协议显式保留。
普通新增算子不登记这些固定输入。独立现代包不读取兼容目录。
沐曦扩展和 NVIDIA 同时使用的固定设备代码归入对应的 `common/cuda_style/<算子>/pinned`。
旧构建目录可能缓存已移走的源根。建议使用新构建目录。若需复用旧目录，只清除
仍指向旧默认值的 `METAX_{I8,MOE,STATE,VISION}_NATIVE_ROOT`、
`METAX_{MROPE,RESIZE}_SHARED_ROOT` 缓存项后重新配置，保留显式指定的外部源。
旧对象是否启用融合存储按最终适配器记录。直连 KV 写入保留独立存储，
不占用融合工厂名额，捕获资格按原对象的 `capture_safe()` 判断。
迁移前后的固定 LM CPU 与 NVIDIA 注册生成物保持一致。CPU 双接口配方通过 37 项
CTest，独立安装消费者复跑 13 个固定 LM CPU 算子。裁去 `legacy/`、发行配方及未选
平台目录的现代 SDK，安装后通过池化和归一化的 3 套共享测试，共 16 个用例。

随后在 A100 构建机用封存的 1,927 份 LM 源码和 295 份安装头，仅叠加本次适配目录迁移，
对照 51 条 NVIDIA 注册生成结果。7 个兼容桥和 6 个原生注册单元在迁移前后的预处理正文
一致，迁移后均通过 CUDA 12.9、SM80、ABI 0 的对象编译。该轮隐藏加速设备。

恢复并校验固定 FlashAttention、CUTLASS、Marlin、TVM FFI 和 sampling 输入后，
A100 的完整 64 路配方已从空目录构建、链接及安装。259 个 Ops 安装头、12 条直接动态依赖
及 718 个强导出与归档一致。其余 4 个导出是 NVCC 为 MoE 匿名命名空间生成的辅助符号，
函数和类型相同，编译单元标识不同。独立 C++ 消费者加载完整安装前缀并通过 13 个固定 LM
CPU 算子。构建和安装消费阶段隐藏设备。
A100 完整重建回执 ·

固定版 InfiniTensor 使用同一重建 SDK 的安装前缀和原 CMake 入口重编。997 项固定输入
一致，38 项非 ATen 实机测试通过，覆盖设备图捕获与重放、Copy 和 workspace 寿命。
该配方保留原有的一项 BatchNorm／MaxPool 跳过。复算逐个核对加载的 Ops、RT 和
框架库，并确认设备释放。正式性能回执仍按各自原制品归档。

固定版 InfiniLM 随后用同一份 Ops `3de074e5…` 和原 Xmake、打包入口重编。构建前后的
1,799 项源码及 gitlink 输入一致。两份 wheel 从独立目录安装。对比固定旧 wheel，
本机生成的 FP16 Llama 通过 B1/P17/D16 eager、设备 Graph 和旧版 Graph 回退。
128 容量的 Graph 请求继续返回 `no_matching_plan` 并执行 eager，512 容量的 Decode 执行
设备图。三条路径均验证缓存重置，共比较 102 步，logits 逐位匹配，token 和执行报告一致。
正式性能和更广的模型覆盖仍按各自原制品登记。

数字 slot、跨重载成员查询和旧选路归 `legacy/include/infini/ops/compat/registry.h`。
兼容层用稳定 provider ID 在装配时解析同一个 Registry 的类型化 holder，并维护
冻结的索引。核心仅在冻结时读取发行配方的默认策略。旧版 `CanMake` 继续逐次判断
实时支持域，旧版 `Make` 和现代 `prepare` 共用内核准备与 Plan 生命周期。旧对象构造
回调和配置资格也由 `legacy/` 的绑定持有。普通 Provider 描述符和 holder 只保存现代
注册与执行所需的数据。兼容对象和 Plan 可保留其绑定，让工厂捕获的资源随对象而非
Registry 的寿命释放。纯现代配方可物理裁去兼容源码。固定实现内部仍有旧类型依赖。
单目录退役还需要迁出这些依赖，并在同一制品上复验旧查询、选路及首次提交开销。

迁移顺序以已经有独立现代实现的算子为起点。先让两个入口共用准备与提交逻辑，再将
数字 slot、旧支持查询和旧对象构造移入 legacy。旧入口在准备或缓存缺项时解析已冻结的
provider 绑定，已准备对象仍直接提交。每批对照原 slot、默认项、`CanMake` 拒绝域、
`Handle::Clone`、workspace 租约与 Graph 行为，并补首次调用和热调用的计时。完成
一个平台的现代配置后，用真实裁剪的源码闭包和安装消费者核验该平台的独立性。

现代核心、接口和正式平台 provider 的编译闭包必须可以在物理缺少 `legacy/` 的
源码树独立建成。新建构建目录时，`INFINIOPS_ENABLE_LEGACY` 默认关闭，兼容构建需显式启用。固定 LM 兼容配方要求 legacy。仅现代接口的
配方使用独立安装前缀，不安装旧头或链接旧入口。
验收要求同一批公共用例在两个配方通过，现代消费者在 legacy 目录物理缺失时通过，
旧消费者在双接口制品上零修改重编并实测。还需完成旧原生类依赖的拆分，尤其是
仍包含旧基类或调用旧桥接入口的平台实现。已保护的调用方完成迁移、恢复路径复验且
用户批准退役后，才从产品树移除 legacy 组件。

当前公共 Provider SDK 头仍为旧对象适配器声明私有访问权限。该声明不要求兼容
头文件存在，纯现代产品也不会编译旧登记；源码完全退役前，还需消去这些访问点。
优先把仍借用旧对象的实现迁成现代 Plan 与兼容包装，共享实际计算和薄的资源层。
然后随相关旧对象退役其私有访问点。这样既能维持固定业务的准备和提交开销，又能
用物理裁剪构建检查迁移后的依赖。

## 4. Graph、测试与分步落地

Graph 资格绑定到实际 Plan、设备和流。分开记录 eager、host replay、原生 capture、
既有图更新、重放及跨 rank 协议。捕获用的准备资源和 workspace 租约必须活到最后
一次在途重放结束。组合 provider 在父计划的选择范围内准备所有子计划，检查依赖成环，
并证明资源分配、串并行关系和绑定规则可捕获。跨厂商库同图需实际证明提交到了同一
捕获域。跨不同运行时的编排可由调用框架组合各自设备段和显式依赖。
发布资格须区分在固定地址上重放、用新地址更新图、换 stream 或 context，以及
多 Plan 并发。单次 capture 探针通过只为对应模式提供证据，公开
`capture_safe()` 仍以准备后已验证的资格为准。把准备结果用作缓存项前须明确
其 stream、地址绑定、workspace 和并发范围。

公共用例按契约维护一次。测试执行器负责在各平台装载数据、分配资源、提交、同步和
比对结果，provider 特有用例只补支持域或资源行为。发布配方声明必需正例和拒绝例，
设备不可用时记录未验收。实际能力清单分开记录已声明、已编译、已注册、已执行、
当期制品已通过。性能、长稳和回退证据绑定已验证的同一发布制品。

持续验收覆盖三种消费方式。最小 SDK 裁掉未启用目录且从独立前缀消费。扩展 SDK
增加一个仓外实现和一个全新契约，复用公共套件，移除扩展后重新配置并确认入口消失。
双接口 SDK 逐项核对旧产品的安装契约与固定模型选路。硬件任务在本地构建验证之外
保留自己的工具链锁、实际加载清单和运行回执。契约增多后，按算子族组织单头消费
和共享套件的编译分片，继续定期跑真实规模的生成、链接及独立安装测试。

| 批次 | 落地与切换门槛 |
| --- | --- |
| 1 | 迁移发行输入和公共用例的归属。最小与兼容配方能裁掉测试/验收源码；对照生成物、安装消费和原配方。 |
| 2 | 用 GEMM、Copy 贯通公共契约与独立发行选择。迁移后只保留一份定义，固定 LM 的生成头、注册、默认和旧 slot 保持原语义。再按算子族扩展。 |
| 3 | 平台 provider 逐批归位并拆分 CMake。先验证所选平台必需厂商依赖，未启用平台缺失时构建照常。每批通过固定 LM 使用的实机正负例。 |
| 4 | 建立现代-only 与双接口交付。迁出旧适配、旧源码依赖和生成入口，验收物理删除 legacy 与保留兼容制品这两条路径。 |
| 5 | 通过跨模型和跨库的接口评审后冻结首批稳定契约及版本共存规则。以线性代数、视觉多输出、有状态算子、量化产物、复合 Graph 和 Python 消费验证接口。 |

目录迁移与性能优化分别验证。切换新产物前将旧发布配方和制品保留为回退基线。
硬件验收受实际工具链、设备和所选软件版本约束，任何平台的通过结果仅适用于其自身配方。
