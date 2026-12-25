# 算子族与可替换性

对调用者，按运算意图命名，优先沿用 PyTorch 常见的函数名、轴与参数含义。InfiniOps 的 C++ 接口显式接收 Context 和输出张量。独立的 prepare 路径用于重复执行。新接口只依赖现代契约与 Registry。

模型衍生的融合接口、架构名称和实现特化参见[算子命名与特化边界](OPERATOR-NAMING.md)。

## 哪些变化值得单独定义

| 变化 | 放置位置 | 判断方法 |
| --- | --- | --- |
| 维数限定、标量展开、参数默认值 | `nn` 入口 | 可以无损映射到已有 Args 和 Attrs |
| 分组、空洞、步长、边界填充 | 同一契约的正交参数 | 可以任意组合，合法性由公共规则判定 |
| 连续、对齐、限定数据类型、限定芯片、空间上限 | 实现的 supports | 只缩小接受范围，不能改变结果和写集合 |
| 缓存追加、原地修改、额外输出 | 契约声明与校验 | 可选状态能由显式参数和元数据完整描述时可共用契约，否则分开 |
| 舍入点、整数溢出规则、归约顺序承诺不同 | 不同的语义契约 | 同一合法输入的可观察结果可能不同，不能互作调优候选 |
| 不同函数签名、历史 slot 或旧 ABI | legacy 适配器 | 当前 API 和设备实现均不能引用旧适配器 |

新算子的声明、实现和共享套件分别位于 `contracts/<family>`、`providers/<platform>/<toolchain>/ops/<family>/<op>` 和 `suites/<family>`。族入口仅在需要组合或简写时提供，普通算子直接使用生成的 functional 接口。每个实现只注册到自己的契约。跨实现共用索引、布局、精度转换等小型内部函数，避免建立多重继承关系。

## 如何选择唯一的目录

先写独立参考公式和可观察的写入，再判断核心操作。原始模型、是否融合、是否求导、宿主框架和后端均不作为公共目录。一个定义只有一个归属。检索关联项时用契约和注册索引，避免复制相同的 JSON。

| 目录 | 判定依据和例子 |
| --- | --- |
| `creation`、`conversion`、`movement` | 分别创建值、转换表示、搬运或重排已有值 |
| `arithmetic`、`activation`、`reduction` | 分别处理逐元素算术、非线性或门控、轴归约 |
| `indexing`、`sampling` | 前者按已有索引访存，后者依据分布或采样规则产生选择 |
| `linear_algebra`、`spatial` | 矩阵映射和低秩修正如 LoRA 归前者。由空间邻域、步幅、填充或块投影决定的算子归后者 |
| `normalization`、`position` | 统计量和归一化结果归前者，纯位置变换归后者。已有 Q/K 归一化带旋转的融合跟随 Q/K 归一化族 |
| `attention`、`sequence` | Q/K/V 加权聚合及 KV 布局归前者，显式历史、递推状态、变长窗口归后者。以历史状态为必要输入的块运算跟随状态更新族 |
| `moe`、`quantization` | 专家路由、分组与专家计算归前者。位打包、量化尺度、编码格式决定输入解释的运算归后者 |
| `loss`、`optimizer` | 目标函数及其求导归前者，带优化器状态的参数更新归后者。普通矩阵计算即便用于损失函数也归原族 |

跨族融合先找已有同类接口。若没有先例，优先选择决定输入组织、持久状态和合法域的那一步。仍有歧义时看主输出，例如线性投影接交叉熵并直接产生损失归 `loss`，只输出 logits 的投影归 `linear_algebra`。不按耗时最长的内核划分，避免换硬件后改变公共布局。正向和同名反向同目录，反向显式声明需要保存的张量及输出梯度。仅为复用低层计算时提取不注册的内部函数。

### 源码层次

以已存在的 `routed_swiglu_moe` 为例，四个国产平台的常规实现按下列结构放置。新增一个实现只添加一个源文件。

```text
contracts/moe/routed_swiglu_moe.json
suites/moe/routed_swiglu_moe.json
providers/ascend/ascendc/ops/moe/routed_swiglu_moe/native.cc
providers/cambricon/bang/ops/moe/routed_swiglu_moe/strided.cc
providers/hygon/dtk/ops/moe/routed_swiglu_moe/native.cc
providers/metax/maca/ops/moe/routed_swiglu_moe/native.cc
```

- 公开层只有 `<family>/<op>.json` 两级路径。例子中的定义和测试共享同一个相对路径。新增常规算子按定义、实现、测试三个文件接入。复用规则时从已有规则头引用，避免为每个算子创建额外描述文件。
- 实现层以工具链构建包为边界。上例的 NVIDIA 实现已在 `providers/nvidia/cublas/routed_swiglu_moe/` 独立构建，ATen 实现位于 `providers/common/aten/operators/`。这些包中的实现也须绑定到各自的公共语义契约。没有独立构建依赖时优先放进现有包的 `ops/<family>/<op>/`。专用 tile 和编译参数留在实现层。
- 一项融合要写清各步运算顺序、各阶段 dtype 与舍入、额外输出、别名、历史状态写入和不合法输入行为。可独立调用的子算子沿用自己的契约。纯临时张量作为实现工作区，无需升格为上层管理的模型中间结果。
- 同一个模型跨多个族是正常情况。要检索模型相关能力，可在文档建立指向算子的清单。模型配置到张量及参数的转换归调用方。不要增加 `architectures/<model>`、`fused/`、`training/` 或 `inference/` 公共目录。

### 容易混淆的边界

| 契约路径 | 决定归属的行为 |
| --- | --- |
| `indexing/sharded_embedding` | 读取多个分片中的行并拼接，越界行贡献零 |
| `movement/masked_fill_rows` | 根据行掩码复制输入或填充指定值 |
| `sequence/masked_update_rows` | 根据行掩码更新持久缓存，同时返回结果 |
| `sampling/block_topk_top_p_mask` | 以块内的累计概率质量选择保留的列，不读写历史状态 |
| `normalization/grouped_dot_rms_gate` | 以归一化点积生成门控值，输出门控结果与归一化结果 |

移动目录时同时核对注册路由、测试、发布锁和设备执行，保留公开 ID，不复制定义。
点名实现时以当前安装的 SDK 为准。按目录自动生成的实现标识可能随归属改变。

### 自动检查和人工评审

运行 `python3 -B tools/check_operator_catalog.py --output <目录>`。用 `operators.tsv` 从 ID 找定义、同路径套件和实现源，用 `registration_routes.tsv` 查设备及包。共享包的源码记录不代表所有平台实测通过。目录检查拒绝非目录表中的族、多层路径、同名多归属、正反向跨族。确需新建语义族时，先解释现有族为何无法容纳，再同步更新上表和检查器中的 `PUBLIC_FAMILIES`。普通新增算子不需要编辑检查器。跨族语义归属和数值可替换性仍需评审。

## 卷积

```cpp
#include <infini/ops/nn/convolution.h>
using namespace infini::ops;
nn::ConvOptions<2> opts;
opts.groups = 4;
opts.dilation = std::array<std::int64_t, 2>{1, 2};
opts.padding = 1;
nn::conv2d(ctx, x, weight, out, bias, opts);
auto plan = nn::prepare_conv(ctx, {x, weight, bias, out}, opts);
```

一至三维入口将标量参数展开为固定数量的轴，再交给同一个 convolution 契约校验形状、分组、别名和存储。相同归一化参数产生相同的计划元数据。分组且空洞的二维卷积只需要一个调用。深度卷积可以由 groups 等于输入通道数来表达。专用内核用 supports 限定通道倍数和布局。

现有独立的 `functional::conv2d` 允许不同的 FP32 归约顺序。通用 convolution 要求从 bias 开始按通道和核坐标顺序累加。迁移前需证明舍入与归约承诺一致。测试包含能区分两种顺序的抵消输入。

## 乘法和融合

- `nn::mul(ctx, a, b, out)` 使用普通乘法。整数输入调用方须保证积可表示。标量参数绑定 mul_scalar。
- `nn::mul<nn::IntegerOverflow::Wrap>` 使用带回绕语义的有符号整数乘法，输出与输入分离。
- `nn::silu_and_mul` 默认在最终输出舍入。显式选择 `SiluArithmetic::RoundGateExp` 或 `RoundGateSigmoid` 时，先按各自的公式计算并舍入 gate。不同公式保留独立的 Plan 类型与调优键。
- 通用张量加法的当前入口是 `functional::add`，接受广播和 alpha，公共身份是 `infini.add@2`。实现文件和旧 ABI 中的版本号不能当作第二个公共函数。

## 接入和验证

在裁剪 SDK 中需要选入相应头文件依赖的契约。使用全契约构建可运行 `semantic_families`，覆盖参数展开、维数错配、别名和策略绑定。默认调用、点名调用、仅校验契约和设备执行的结果分别记录。厂商库对某个布局的限制不得写成公共算子的限制。

同一设备的默认实现拒绝当前绑定时，DOMAIN 实现可接收该绑定。点名调用只允许对应实现。准备或提交后出现错误必须直接返回，禁止改走另一实现。加入在线候选还需要证明无副作用、语义可替换、计时可信。无法安全重放的状态型操作禁止用真实用户数据试跑。

每个契约在同路径的 `suites/` 文件中直接声明 `tensor_cases`，包括输入、独立参考输出、存储布局及适用的拒绝用例。启用测试安装后，`InfiniOps_TENSOR_CASE_DIR` 提供公共数据，`InfiniOps_SUITE_DIR` 还保留可选的独立参考检查。源码和安装用例均使用同一张量格式。自定义外部测试不能代替共享用例。
