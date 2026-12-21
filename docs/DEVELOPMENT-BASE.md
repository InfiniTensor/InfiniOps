# InfiniOps 开发基础版

## 本轮代码审核范围

本分支保留 `cc775aa` 的提交历史。为方便核对早期实测记录，下面列出原始构建提交
和本分支中具有相同 Git 文件树的提交。后续修改需要按改动影响重新验证。

| 历史记录 | 本分支等价提交 | 对应范围 |
|---|---|---|
| `552c83a` | `4658533` | 五平台固定框架代表用例使用的 SDK 源码 |
| `5851a22` | `06dffdf` | 补齐构建脚本、安装校验与设备记录后的开发基础版 |

在此基础上，`2be0618` 增加显式私有输入锁和 Ninja 重配测试，`a4834e7` 修复
CNNL 创建失败后的资源所有权，`b677db6` 在访问布局前检查形状和步长数量。
这三项修改没有增加公开算子、改变默认实现或移除 legacy 入口。
现有五平台实测记录保留原版本范围。新版源码的主机回归不能替代设备或整模验收。

## 安装与故障处理

- 安装前先比对链接生成的库、公开头、契约索引、provider 来源锁以及配方指定的 RT 回执。
  旧版已安装契约索引但缺少 `share/InfiniOps/sdk-headers.sha256` 时，请安装到新前缀，
  避免旧头文件残留。重新配置后先构建再安装。预检失败不会执行平台包的安装规则。磁盘写满等安装中途错误
  仍需使用独立前缀重建，保留原有可回切的 SDK。
- Linux 发布工具使用 GNU ld 或 LLD 的 `--trace` 和 `readelf` 检查已锁定的链接输入。
  `sdk-link.log`、`tensor-link.log` 保存构建及链接器输出。`verified_input_libraries`
  表示声明文件校验，`verified_link_libraries` 仅收录实际链接确认的输入。未直接链接的
  动态依赖仍须通过加载测试核对。
- 昇腾 Cast、Mul、Softmax、Matmul 的复用执行器在首次失败后停止提交。调用方应先处理
  异常并按设备要求排空，再重新准备。禁止在同一次调用内隐式重试。
- NVIDIA Copy 只在新分配布局元数据时等待上传事件。缓存命中、执行和图回放不等待该事件。
  执行与准备应使用相同 CUDA context，允许在归属一致的不同流间重绑。

## 开发约定

团队可以从本分支继续开发算子、平台包、兼容适配和公共用例。生产环境继续使用
[已经验证的十份制品](STABLE-BASE.md)。这里单独列出本轮 Git 源码的验证结果，
避免把旧包的性能、恢复和框架测试套到新生成的二进制上。

## 可以依赖的边界

- 新接口由版本化契约生成，共用 Registry、Plan 和 provider。旧调用入口沿用
  `legacy/` 的映射、默认 slot 和对象协议。保持现有契约内容与精度策略。
- 普通算子需公共契约、实现、共享用例三份文件。自动发现包中的第二个实现可只加一个
  源文件。已用 [ExampleMul](../tests/fixtures/new_operator) 和
  [仓外 Add](../examples/external_provider/add_reverse.cc) 实测，均未改核心。
  需要新工具链、验证规则、旧接口或改变产品选择时，按[开发规范](ADDING-OPERATORS.md)增加相应内容。
- 固定 InfiniLM `1b005e15` 与 InfiniTensor `703596a9`。保持各自原有 ABI、
  RT 及合法执行路径。完整上游覆盖范围见 [master 差异](MASTER-GAPS.md)。
  [审查时的计划](BASELINE-ACCEPTANCE-PLAN.md)和[架构说明](LIBRARY-ARCHITECTURE.md)供追溯。

## 2026-12-13 固定框架实测

见[五平台 legacy 接入与性能记录](../verification/framework_legacy/README.md)。
部署时使用匹配的新 SDK 与原源码重编的框架产物。昇腾与海光都已复现旧 InfiniLM 二进制直接换库失败。
沐曦 20022 恢复后已完成[双框架设备复测](../verification/framework_legacy/metax/README.md)。
五个平台的十个固定框架组合均已通过代表用例。沐曦沿用原 RT 的 eager 路径及设备图拒绝行为。

## 2026-12-13 前期 SDK 验证

开发提交 `552c83a` 固定了安装后的源码扩展接口、按设备和型号筛选实现的实验入口、
公共用例的整数精度及构建时运行库隔离。保留 legacy。固定产品没有改为自动选路。

| 范围 | 已执行 | 仍缺 |
| --- | --- | --- |
| Linux CPU | 兼容模式 28/28、关闭兼容层 21/21、安装后独立执行器 1/1 | 不替代各设备验证 |
| 五平台 × 两框架 | 下表十行均核对了原 RT、ABI、生成契约清单；用各行编译器和对应头编译、运行主机选择测试 | 该测试用模拟设备与计数器，不证明厂商内核可执行 |
| A100 | 两种 RMSNorm 实现发布、恢复和两张图交替重放 20 次。Tensor 配方 SDK 完整构建安装，新旧接口消费及两个 GPU 算子性能对照 | 未跑本提交的完整 InfiniTensor；LM SDK 和框架仍需完整重建 |
| 昇腾、寒武纪、沐曦、海光 | 分别在原构建环境重新配置两行并通过上述主机测试 | 每个平台各两份 SDK 及对应框架重建、设备实跑和回切 |

[本轮测试边界、复跑命令和原始数据](../verification/extension_ab/)。
表中“仍缺”记录该次 SDK 检查结束时的状态。后续框架重编和设备结果见上方实测记录。
本版不以接入新型号、增加模型或迁移所有 master 算子为条件。

## 2026-12-12 验证

| 项目 | 已确认的结果 | 适用范围 |
| --- | --- | --- |
| Linux CPU | SDK 验证工具完成 64 条命令，兼容构建 27/27、关闭兼容层 20/20、独立安装消费 1/1 通过 | 仓外实现、移除后重配、新契约、多翻译单元、裁剪、拒绝漏跑，安装头覆盖 97 份契约。契约数不代表设备实现数 |
| 配方 | 五个平台共十行配置通过，匹配原 RT 库哈希、C++ ABI 和生成契约清单。四项离线配方测试通过 | 配置核对不含框架打包或设备计时 |
| A100 / Tensor | 从干净 Git 检出构建安装 SDK，核对七份输入库，独立 CMake 工程实际加载新 Ops 和固定 RT，旧接口及现代接口通过 | 该消费程序执行 CPU Add，未以此认定 GPU 端的整框架通过 |
| typed Fill | CPU、A100、沐曦、海光各执行 10 个共享用例、20 次调用，另测地址重绑和浮点属性 | [定向结果](base-fill-results.json)来自最小 SDK。A100 原路径复现过 I64 低位丢失和 I8 错误进位 |
| 昇腾 | Release 故障注入、两种工作区策略的真实捕获与扩容后重放、ABI 0 的 28 项及三种精度 Matmul、ABI 1 的 RMSNorm 重放通过 | 原 InfiniTensor 代表场景做了 20 次捕获和 80 次重放，与 eager 的 20 组输出摘要一致。独立探针限制见下文 |

CPU 全流程已在干净检出的 `dbaa91c` 上复跑。SDK 报告 SHA-256 为
`065b7ebba1b25ad98a0a0cdd02b7fa4d924908b9e36970fd6090e5f27a9b036e`。
两组 CTest 内部的 Python 测试各有一项 ABI 相关和五项
可选检查跳过，仓外执行器必测项实际执行。GitHub Actions 已配置相同的
[CPU 入口](../.github/workflows/cpu-base.yml)，本轮在 Linux 节点运行，未在 GitHub 上触发。

A100 / Tensor 构建使用 `de67cbaf674fbe923a6e2dc2d904f8d8032acbac`。
`libinfiniops.so` 的 SHA-256 为
`abca6733d0ecbd6b8e2bb0cab1480ea0e30ef815cef348ec276df3c9238d5237`。
此后的昇腾工作区改动只在该平台包中装配。

## 从干净检出复现

Linux 上使用 CMake、Ninja、G++、Python 3.12、NumPy 1.26.4 和 Git。输出目录须全新，放在源码和依赖目录之外。
CPU 脚本从本地 RT 仓库提取锁定提交 `cd1d4825`，在独立副本中生成头文件。

```sh
bash tools/check_cpu_base.sh /work/InfiniRT /tmp/ops-cpu
python3 -B tests/test_base_profiles.py
```

[十行产品锁](../profiles/base/products.lock.json)中的 `reference` 保存旧包、恢复包、
默认值清单和原测量结果。使用 [构建入口](../tools/build_base.py)选择一行。

| 平台前缀 | lm 的 ABI / 契约数 | tensor 的 ABI / 契约数 |
| --- | --- | --- |
| a100 | 0 / 55 | 1 / 14 |
| ascend | 0 / 56 | 1 / 11 |
| cambricon | 0 / 55 | 1 / 10 |
| metax | 1 / 55 | 1 / 14 |
| hygon | 1 / 57 | 1 / 11 |

先按目标平台准备锁中的工具链和运行库环境，包括编译器、Python 和厂商工具包。
在节点生成路径模板并填入实际绝对路径。每行使用独立文件，`libraries` 下是具体库文件。
RT 及其他前缀按该行指定，不能把 LM 的 RT 当作 Tensor 的 RT。

```sh
python3 -B tools/build_base.py a100/lm > /tmp/lm-inputs.json
python3 -B tools/build_base.py a100/tensor > /tmp/tensor-inputs.json
```

填完后可先做配置核对，去掉 `--configure-only` 并更换输出目录即可实际编译和安装。
加 `--framework` 时，框架源码必须使用指定提交、含固定子模块且工作树干净。
LM 还需预装 Xmake 离线依赖及 Python 打包工具。即使仅构建 LM SDK，也需指定仅含 RT、
CCL 和该行附属库的 `--dependencies` 前缀，不能含原 Ops 安装。

```sh
python3 -B tools/build_base.py a100/lm --inputs /tmp/lm-inputs.json \
  --out /tmp/ops-config --configure-only
python3 -B tools/build_base.py a100/lm --inputs /tmp/lm-inputs.json \
  --dependencies /opt/lm-deps --framework /work/InfiniLM --out /tmp/ops-lm --jobs 4
python3 -B tools/build_base.py a100/tensor --inputs /tmp/tensor-inputs.json \
  --framework /work/InfiniTensor --out /tmp/ops-tensor --jobs 4
```

完整构建在输出目录写入 `sdk/`，安装说明位于 `sdk/share/InfiniOps/release/`。
`commands.json` 记录启动参数，`receipt.json` 只在成功后写入。
指定 `--framework` 时，Tensor 在配置和编译后两次核对 CMake 缓存中的
InfiniOps 开关、头文件目录、库路径和 ABI。LM 核对 wheel 内的 Ops、
锁定的 RT、CCL 和配方指定的 sampling、TVM FFI，并比对本次构建的 Python 扩展
与 LM runtime。外置的 Torch、FlashAttention 等仍按对应配方检查，不要求打入 wheel。
单独分发验证脚本时，保留根目录 `tools/lm_wheel.py` 供两个构建入口共用。
`required_toolchain` 表示配方要求。运行时还要核对真正加载的库，成功构建的
`device_qualified` 仍为 `false`。

## 已知限制与发布边界

1. 昇腾的两个池按上下文、流和用途区分资源。非零工作区需预热，捕获时拒绝临时扩容。
   同一工作区的图重放和 eager 调用必须串行。图引用过的旧块保留至池析构，
   多次捕获并扩大容量会增加显存占用。先销毁图再销毁池，其余上下文资源由 CANN
   回收。池存活期间不支持重置后复用上下文句柄。
2. 昇腾 ABI 1 的 [InfiniTensor 接口测试](../verification/ascend_f43/) 在固定框架环境中
   9/9 通过，覆盖 Add、Mul、Cat、Matmul、RMSNorm。对照实测只加载动态库、
   未初始化 torch_npu 时，前四种算子的五项首个输出保持初值。新旧工作区均可复现。
   该 ATen 配方依赖宿主初始化，不承诺裸进程直接加载即可运行。
   测试入口负责重现宿主启动顺序，公共 SDK 未引入隐式 Torch 初始化或回退。
   [工作区测试](../verification/ascend_workspace/)单独覆盖真实 CANN Graph 和故障注入。
3. Fill V1 沿用发布过的属性相等规则。使用准备时绑定的 NaN 或带符号零，请调用
   `plan.run(context, args)`。显式重新传属性仍按浮点相等规则比较。
   旧调用缓存实测覆盖 4096 种元数据、两个串行流标识及清理后重建，尚无统一的缓存容量上限。
4. 交付新二进制前，逐行使用同一 Git 提交重建 SDK 和固定框架，核对加载身份、原有代表路径、
   回切及稳态性能。沿用 3% 对照范围，冷启动单列。只有发生回退或确有证据缺失的行才追加定位。
   不扩大到新模型、训练、在线调优和全量 master 迁移。
