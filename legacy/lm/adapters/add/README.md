# 固定 native Add 的私有执行视图

该适配只替换原 `lm.native.cpu.add.0` 与 `lm.native.nvidia.add.0` 路由的具体 C++ 类型，provider ID、slot、完整/短重载契约、默认选择、Registry/Plan、校验和资源状态协议不变。它不新增运行时选择层，也不改变公共 RT TensorView ABI。

`INFINIOPS_LM_BORROWED_ADD` 默认 ON；OFF 在配置时恢复两个原始具体类型。两者不会同时注册，其他 62 个 native provider 保持原注册代码。CPU-only 构建只有原 13 个 native provider。

`legacy/tools/prepare_native_add.py` 根据 `recipe.json`、原 source manifest 和固定 source lock 验证四个 native Add 输入及公共 base/Add 输入。仅对 build 目录内的副本执行固定次数的类型/形参变换；输入 hash 或匹配次数变化立即拒绝。原 192 个 native 输入、CPU OpenMP Compute 计算体、CUDA 提交体和 kernel.cuh 均不修改。非模板 CPU 类避免 GCC 8 泛型 lambda 隐式 this 捕获缺陷，执行类型仍是同一个借用代理，计算体无任何改写。

原构造器仍接收拥有元数据的 Tensor，base/Add 保存完整 shape/stride/dtype，CUDA 构造器仍拥有设备元数据 buffer。`BorrowedTensor` 只在同步主机提交表达式中借用现存 TensorView；禁止从临时 Tensor 构造。原 Compute/OpenMP 完成后才返回，CUDA 仅收到数据和设备元数据指针，不收到主机代理。没有任何准备对象保存该代理。

只有完整显式输出重载通过私有 facet 直接调用 `run`。短重载继续沿原 Key 默认 alpha=1 和 virtual 入口执行；不能把构造时的 alpha 当成短执行默认值。新的严格 typed Plan 与其他 provider 不受影响。

生成审计 `add-execution-audit.json` 包含实际 ON/OFF、设备集合、输入和私有辅助头 hash、生成器 hash、变换版本/次数、未改变的 body hash 及生成头 hash，并安装到 `share/InfiniOps/migration`。代理、适配类和执行特化为内部符号，私有头不安装。切换设备或关闭适配时，仅清除本工具 `.generated-files.json` 中已知的固定生成文件，保留用户文件，拒绝越界或符号链接输出。

清理范围是专用 Add 开关和设备切换。整个 `INFINIOPS_ENABLE_LM_COMPAT=OFF` 沿现有构建模式不再编译或安装私有生成物，不额外清空历史 legacy build 目录。产品 SDK 使用新的安装 prefix；不宣称复用旧 prefix 会删除所有旧头或审计文件，实际接口激活仍由安装的 `build_config.h` 决定。

验证包括 `test_native_add_adapter.py` 的源污染/伪造recipe/变换次数/所有权/切换/64注册边界，以及同源公开 API 矩阵 `test_add_public_matrix.cc`。独立安装消费项目为 `tests/installed_add_consumer`，只通过 `find_package(InfiniOps)` 链接 SDK；NVIDIA 消费测试设置 `INFINIOPS_TEST_CUDA=ON`。完整发布资格仍依赖全部协议测试、固定 LM 与性能对照，单个 Add 实验不能替代这些门槛。
