# AscendC 原生实现树

这个目录提供 Ascend910B2C 的原生实现，使用 CANN 9.1.0 工具链。单文件中同时给出设备内核与类型化宿主实现，宿主使用 `INFINIOPS_IMPLEMENTATION` 注册。编译设备端时，CANN 提取内核入口并生成调用头。每个 SDK 按所选文件构建一个静态内核库。

- 设置 `ASCEND_HOME_PATH` 或指定 `INFINIOPS_ASCENDC_CANN`。训练主配置通过 `INFINIOPS_DISCOVER_PLATFORM=ascend` 自动发现此目录。
- 独立验证可以只指定 `INFINIOPS_PLATFORM_PACKAGES=ascend/ascendc/ops` 并关闭 Legacy、Portable 和内置 CPU。只构建某个实现时，可同时设置 `INFINIOPS_FILES_ascend_vector=sequence/clover_live_mask/native.cc`。
- 新建 `<family>/<contract>/<implementation>.cc`。给设备内核定义全局唯一的符号，宿主包含相应的 `aclrtlaunch_*.h`。`device/kernel.h` 负责设备上的访存、舍入与数学函数，`launch.h` 检查上下文和提交状态。
- 同一个算子的不同实现也需要不同的设备入口。默认执行由 Registry 选取。不能通过读回主机计算、伪造成功或改写共享测试规避设备不支持的情况。

## 适用范围

这些实现侧重稀疏、控制和小规模计算。按请求在单个设备核上顺序更新状态，FP32 中间值按算子契约在指定位置舍入。支持域由公共契约与每个文件中的 `supports` 共同决定。布局、容量和设备约束是当前实现的限制，不应添加到公共定义中。

- MoE 直接投影使用局部数组，隐藏维度和中间维度上限为 512。分离矩阵列表的 DeepSeek 路径支持至多 4 个专家。路由选择支持至多 256 列。
- CPU 控制的分页解码通过内核启动参数传递主机上的逻辑长度和页号，每行最多 8 个逻辑页。注意力数据在设备上计算。解码和预填充的输出头宽上限为 1024。
- 采样使用调用时的 seed 和 offset，按行派发。只在宿主读取公共契约声明为宿主存储的控制量。当前支持 FP32 top-p 控制和不超过 512 列的词表。
- Gated Delta 的工作状态以 FP32 存在设备核上，键宽上限为 256。Clover 局部注意力支持 128 维头和至多 32 个 token 的块。
- Marlin 内核直接访问打包权重。重排、零点和缩放表共用 `providers/common/marlin/layout.h` 的寻址定义。
- 这些内核使用显式 RT 流，未声明图捕获资格。按调用成本选择实现时，需要另做大形状和并行性能测量。
