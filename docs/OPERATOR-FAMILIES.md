# 算子族与可替换性

对调用者，按运算意图命名，优先沿用 PyTorch 常见的函数名、轴与参数含义。InfiniOps 的 C++ 接口显式接收 Context 和输出张量。独立的 prepare 路径用于重复执行。新接口只依赖现代契约与 Registry。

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
