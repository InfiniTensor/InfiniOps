# ATen 算子包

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
- 当前实现要求对应设备已激活，`Context::stream` 为空，实际提交使用后端当前流。
  显式流暂不支持。调用者负责保证当前流可见的数据已就绪，并保持输入、输出和
  工作区存活直至完成。非 CPU 后端需要预先初始化匹配的设备运行时。
- 在实现文件包含契约头并通过类型化的 `bind<Impl>` 注册。构建系统从实现包含的
  头文件发现依赖。新增契约与用例遵循 [算子开发指南](ADDING-OPERATORS.md)。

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

## 单算子基准

每条记录应包含契约名、设备、数据类型、形状、步长、属性与输出选择。
先对独立参考结果逐项验算，再预热。复用输入和输出，对每次公开算子调用单独计时，
直到该次设备执行完成。保留原始样本和中位数。数据构造、参考计算、输出回读和
验算在计时区间外进行。单独报告临时内存的统计来源。变更计时入口、精度、同步方式
或输出集合后，应重新建立同口径基线。
