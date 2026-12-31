# ATen 算子包

批量接入第三方算子库时，参见[生成式 Provider 的映射、回退与验证](GENERATED-PROVIDERS.md)。

`common/aten/operators` 在构建时绑定一种 InfiniRT 设备。调用者使用契约生成的
C++ 入口和预分配的输出。ATen 和厂商内核是实现细节。公共头文件、派发和调优
无需了解上层框架、模型或业务阶段。

## 接口边界

- 按数学运算组织契约。需要额外统计量时，用明确的输出表达差异，例如
  `rms_norm_with_stats` 返回归一化结果和逆均方根。反向算子独立接收上游梯度和
  所需中间量，不读取自动微分状态。
- `lora_linear` 的秩由两个低秩矩阵决定。`indexed_linear` 的行数由索引向量决定。
  `indexed_linear` 保留行维度，输入 [N,H] 和 K 个索引返回 [N,K]。
  `patch_projection` 从权重推导输入通道数和窗口形状，按批次、行、列展平。
  `causal_depthwise_silu` 使用权重给出的卷积核宽度，允许宽度超过序列长度。
  `scaled_masked_softmax` 支持矩形分数矩阵，掩码可在批次和头两个维度广播。
  专用实现必须检查形状和布局，未命中时仍须在同一设备上计算。
- `categorical_sample` 接收 logits、外部均匀随机数和温度，输出索引与对数概率。
  `indexed_log_softmax_backward` 接收外部梯度和索引，重复索引的梯度累加。
  采样和求导可单独使用。随机数生成、标签评价、梯度来源由调用者决定。
- 调用前初始化相应运行时并激活目标设备。可以把 InfiniRT 的原生流或队列句柄
  传入 `Context::stream`。留空时沿用当前 ATen 流。CPU 仅接受空流。
- 在实现文件包含契约头并通过类型化的 `bind<Impl>` 注册。构建系统从实现包含的
  头文件发现依赖。新增契约与用例遵循 [算子开发指南](ADDING-OPERATORS.md)。

## 显式流和内存顺序

`make_context(client)` 使用 InfiniRT 内存客户端的分配流。手动构造上下文时，
`ctx.stream` 同样借用原生流句柄。流须来自当前设备和上下文，调用者要保证
该流、张量及工作区存活到设备完成访问。在 InfiniRT 可查询流的归属时，算子包
检查它与当前上下文是否一致。海光通过 HIP 检查流所属的设备。仅能查询当前
上下文的平台（例如昇腾）仍由调用者保证流归属。跨流生产者和消费者之间的
依赖交给 InfiniRT 管理。

直调和预编译计划在每次执行时临时切换 ATen 流。这个范围覆盖原生内核、库调用
和临时张量的分配，正常返回和抛出异常时均恢复调用线程原来的流。算子包不拥有、
销毁或同步调用方的设备流。昇腾显式流在返回前下发该流的宿主队列，
设备端执行仍是异步的。沐曦的工具链没有配套的 CUDA 兼容头，使用 MACA
外部流地址注册到 c10，并在提交前从当前 mcBLAS 句柄回读队列核对。

## 单独构建与检查

准备与目标设备和编译器 ABI 匹配的 InfiniRT 与 ATen。将 `RT_PREFIX` 设为已安装
的 InfiniRT 前缀，`TORCH_ROOT` 指向含有 `include/ATen` 与 `lib` 的目录。
以下命令构建仅启用此实现包的 CPU 测试版本。

```sh
cmake -S . -B build-aten -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$RT_PREFIX" -DBUILD_TESTING=ON \
  -DINFINIOPS_ENABLE_SUITES=ON -DINFINIOPS_ENABLE_LEGACY=OFF \
  -DINFINIOPS_ENABLE_BUILTIN_CPU=OFF -DINFINIOPS_ENABLE_PORTABLE=OFF \
  -DINFINIOPS_PLATFORM_PACKAGES=common/aten/operators \
  -DINFINIOPS_ATEN_TORCH="$TORCH_ROOT" -DINFINIOPS_ATEN_DEVICE=cpu
cmake --build build-aten --parallel 2
ctest --test-dir build-aten --output-on-failure
build-aten/infiniops_shared_suites --device cpu --include-registered --profile-native --keep-going
```

选择加速设备时更换构建目录并设置下表中的设备参数。架构值为构建示例。
配置匹配的厂商工具链与运行库搜索路径，使用设备上的独立调用程序做性能验证。

| INFINIOPS_ATEN_DEVICE | 加速内核构建选项 |
| --- | --- |
| nvidia | `-DINFINIOPS_ATEN_CUDA_ARCH=80` |
| metax | `-DINFINIOPS_ATEN_MACA_KERNELS=ON` |
| cambricon | `-DINFINIOPS_ATEN_MLU_ARCH=mtp_592` |
| ascend | `-DINFINIOPS_ATEN_NPU=$NPU_ROOT -DINFINIOPS_ATEN_ASCENDC_ARCH=dav-c220` |
| hygon | `-DINFINIOPS_ATEN_DTK_ARCH=gfx936` |

### 选择实现

`INFINIOPS_ATEN_MODE` 默认为 `manual`，保留手写实现和上表的可选设备内核。
`generated` 保留设备和流支持，跳过手写加速内核。可用
`INFINIOPS_ATEN_EXTENSION_UNITS` 显式追加提供扩展注册的单元，例如 `delta`。
`both` 同时编入手写实现和生成映射。CPU、NVIDIA、沐曦和海光的
`training.cc` 已注册 `activation/gelu_backward` 与 `reduction/softmax_backward`，
因此 `both` 在这些设备上排除这两个生成映射，避免重复注册同一实现 ID。
如需指定测试这两项生成映射，请单独使用 `generated` 构建。昇腾和寒武纪
跳过该手写训练组，生成映射仍受设备注册与类型检查约束。

生成实现先在独立 SDK 核验。已有同设备实现时，生成映射作为扩展参与选择。
尚无实现的契约可能由生成映射提供默认实现。切换模式后检查生成清单、
实际注册和显式流，再决定是否用于训练。

### 独立流测试

[流测试](../tests/test_aten_stream/)通过公开接口执行 Bias Activation，分别覆盖
连续输入和有行间距的输入。测试在一个非默认 ATen 流内调用算子，验证调用者的
流得以恢复。显式流路径另由 InfiniRT 创建流，依次提交清零、直接调用、设备端
快照、再次清零、计划调用和第二份快照，最后只同步测试创建的流并检查四份输出。
CPU 测试检查非空流会被拒绝。

在对应的构建环境中将 `LIB` 指向算子包构建目录。以下以 NVIDIA 为例。
沐曦、海光的设备名同样为 `cuda:0`，对应的枚举值改用 `kMetax`、`kHygon`。
寒武纪用 `kCambricon` 和 `mlu:0`，昇腾用 `kAscend` 和 `npu:0`。

```sh
cmake -S tests/test_aten_stream -B build-stream \
  -DCMAKE_PREFIX_PATH="$RT_PREFIX" -DSOURCE="$PWD" -DLIB="$LIB" -DDEVICE=kNvidia
cmake --build build-stream
python3 tests/test_aten_stream/run.py --device cuda:0 --library build-stream/libcheck_stream.so
```

## 单算子基准

每条记录应包含契约名、设备、数据类型、形状、步长、属性与输出选择。
先对独立参考结果逐项验算，再预热。复用输入和输出，对每次公开算子调用单独计时，
直到该次设备执行完成。保留原始样本和中位数。数据构造、参考计算、输出回读和
验算在计时区间外进行。单独报告临时内存的统计来源。变更计时入口、精度、同步方式
或输出集合后，应重新建立同口径基线。

## 训练基础算子的可选 ATen 实现

选择 `common/aten/operators` 的 `manual` 或 `both` 模式时，可用 `Policy{std::string("aten.") + Contract::key}`
显式选择以下契约。此组只接受连续 FP32。沿用包的设备检查、借用视图、流守卫及
禁用自动混合精度的规则。CPU 与映射到 ATen CUDA 的运行时可注册，使用
PrivateUse1 的目标不注册这一组，以免回到插件。未改变原生设备包的默认选择。

|契约|ATen 入口|范围|
|---|---|---|
|SafeSoftmax|`_safe_softmax`|有对应 ATen 头文件时注册。返回值复制到调用方输出，全负无穷行返回正零|
|SoftmaxBackward|`_softmax_backward_data_out`|使用保存的概率与上游梯度|
|LayerNormTraining|`native_layer_norm_out`|最后一维，输出、均值和逆标准差一次提交|
|LayerNormBackward|`native_layer_norm_backward`|按掩码请求梯度。ATen 需要的参数模板及返回梯度可能占用临时空间|
|GeluBackward|`gelu_backward_out`|精确 erf 和 tanh 近似两种模式|

使用包含这些接口的 CPU 版 ATen 构建并安装 SDK 后，可运行独立消费端。
命令中的前缀分别指向安装目录。运行时需要能解析对应的 ATen 动态库。

```sh
cmake -S tests/test_aten_training -B build-aten-check -DCMAKE_PREFIX_PATH="$OPS_PREFIX;$RT_PREFIX"
cmake --build build-aten-check
ctest --test-dir build-aten-check --output-on-failure
```

设备发布前应在目标运行时验证算子符号、外部流、重绑和数值误差。
CPU 测试不代表加速器性能。需要避免中间张量的融合注意力应直接选用对应的注意力提供者。

## 可选的存储类型探测

在生成模式中，默认保留宽无符号类型和私有后端 FP64 的保守限制。需要扩展支持时，
从本次检出的契约、映射和测试生成探测计划。在目标 SDK 的空闲设备上单独执行，
再把报告作为配置输入。下面以已通过可见性掩码隔离的单张 NVIDIA 卡为例。

```sh
python3 -B tools/probe_aten_types.py --output plan.json plan nvidia
python3 -B tools/probe_aten_types.py --output capabilities.json run plan.json cuda:0
```

在原有 ATen 构建参数中追加
`-DINFINIOPS_GENERATED_aten_CAPABILITIES="$PWD/capabilities.json"`。
沐曦、海光使用各自的计划和 CUDA 兼容设备，昇腾、寒武纪分别使用 npu 和 mlu 设备。
Linux 探测进程记录设备型号、Torch 编译配置摘要、SDK 根目录，以及映射的 Torch
与后端组件文件摘要。配置阶段只检查文件，无需导入 Torch 或占用设备。设备架构、
插件、运行库、安装位置或构建环境变化时须在目标环境重测。计划与报告随构建产物
一起保存，不能跨环境复用。报告摘要用于发现意外变化，须在可信主机上运行。

探测在独立流上调用目标重载。对每个非空样本，从逻辑值和期望结果重新构造连续、
带填充和增加批维的布局，适用时改变轴写法或调度属性。FP64 另外执行低位扰动，
在连续主机张量上生成双精度参考。私有后端要求直接设备注册。
每行的 `checks` 包含各布局在普通和精度检查时的状态及错误详情，分别标记
替换输出、输入修改、两端保护区或填充区修改、数值误差与低位丢失。
行级 `reason` 仅展示首个错误，不能用于推断其他布局的能力。

以契约和有序类型元组为单位，分别考核连续、非连续和空输出。每个非空布局域
内的所有变体验证通过才可开放对应的候选。空样本仅验证无写入，不能独立授予
或撤销非空精度资格。生成清单的 `tested_domains` 记录通过的域，版本排除、
精度与属性保护仍有优先权。未验证的组合继续拒绝。
该报告仅用于生成候选，发布前仍须对实际编译的 SDK 运行显式流测试，同时验证
公开入口和指定实现。详见[测试说明](../testing/README.md)。
