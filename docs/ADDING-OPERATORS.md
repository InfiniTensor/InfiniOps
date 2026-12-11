# InfiniOps 算子开发规范

公共声明归算子族，实现归平台包，共享测试归算子族。旧签名、数字 slot 和默认选路归
`legacy/` 与发布配方。新实现由同一 Registry 选择成 Plan，由 provider 准备和执行。

## 接入时改哪些文件

| 场景 | 最小改动 | 何时需要额外改动 |
| --- | --- | --- |
| 给已有契约增加实现 | 在已配置的自动发现源码包中加一个实现文件，使用 `INFINIOPS_REGISTER_PROVIDER` | 包显式列出源码时更新包自己的入口。新增支持域时补共享用例。用户明确要求改变发行默认时更新对应配方 |
| 增加一个新算子 | `contracts/<family>/<op>.json`、一个 provider 实现、`suites/<family>/<op>.json` | 复用已有规则才能保持三份内容。新语义需要额外校验规则，多文件内核或厂商库需要包配置 |
| 为现有算子接入一个新平台 | 首次建立平台包与工具链配置，此后按契约逐项添加实现 | 有新 InfiniRT 设备类型时更新设备目录并固定 RT 版本。新增平台的测试资源适配由该平台测试包注册 |
| 迁入 master 的旧接口 | 保持原签名、可用性和 slot，增加或复用现代契约、实现与共享套件 | 对应 `legacy/` 生成映射和配方需单独更新，并做固定调用方的零源码修改重编 |

三文件做法已通过普通 CPU 二元算子样例验证。样例是
[`tests/fixtures/new_operator`](../tests/fixtures/new_operator) 下的契约、实现和用例。
已有契约的单文件实现见 [Add 仓外样例](../examples/external_provider/add_reverse.cc)。

## 1. 先确认公共语义

1. 在 `contracts/` 按数学语义找已有算子，优先复用契约及其 `suites/`。
2. 新契约写明稳定 ID、版本、重载、输入输出、dtype、shape、stride、别名、写入范围、
   状态和精度。复杂规则使用独立的纯校验函数。改变舍入、状态、别名或精度语义时，
   新增契约版本或语义入口，保留现有调用的行为。
3. 通过 `INFINIOPS_PUBLIC_CONTRACTS=<family>/<op>` 选择仓内契约。平台包可用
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

## 3. 测试数据共用，执行资源由平台提供

1. 已有契约先跑原共享用例。新契约提供独立参考和典型、边界、错误用例。涉及 inplace、
   状态、非连续输入或整数时，补相应的写入范围、地址重绑或精确结果断言。
2. 选择实际 provider 和设备，核对设备、provider、契约及执行数。需要图能力时，
   补一次准备、捕获、重放和释放验证。拒绝、未运行和数值通过分别记录。
3. 运行 CPU 回归并用安装后的 SDK 构建仓外消费者。平台实现补受影响设备的共享套件。
   改动涉及默认路由、兼容协议或框架依赖时，再跑对应配方的框架回归。

测试执行器的接入和命令行见 [共享测试入口](../testing/README.md)。
每次变更只重跑受影响的合同、实现及发布配方。
