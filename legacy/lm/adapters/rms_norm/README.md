# 固定 native RMSNorm 的私有执行视图

此适配只替换 `lm.native.cpu.rms_norm.0` 与 `lm.native.nvidia.rms_norm.0` 的具体 C++ 类型。两个旧重载 facade 与现代契约 view 仍经同一 Registry/Plan、同一物理实现注册；ID、slot、默认选择、严格校验、Handle/Config 所有权协议不变。

`INFINIOPS_LM_BORROWED_RMS` 是构建期开关。ON 使用派生适配类，OFF 恢复同一个 slot 的原具体类型，两者不会同时注册。工具仅在 build 目录生成文件；输入 hash、固定源锁、manifest、变换次数和生成头 hash 任一不匹配即拒绝。切换设备或开关只删除工具拥有的固定文件，私有头与类型不安装到公共 SDK。审计 JSON 记录实际开关、设备、输入/工具/辅助头/生成物 hash 和计算体 hash。

原 `RmsNorm` 构造器仍拥有准备元数据。完整执行重载的 `BorrowedTensor` 只持有当前调用中的 `const TensorView*`，禁止从临时对象构造，也不保存在准备对象中。CPU `Compute` 和 CUDA 提交体只替换形参类型，数学体与设备 kernel 不变；NVIDIA 具体类的空输出 guard 保留在 `run` 入口，唯一额外改名是调用相同父实现的 `Base::run`。公开 virtual override 仍保留原签名。

短重载继续沿原 Key 的构造期 epsilon 和 virtual 规则；完整重载继续使用本次传入的 epsilon。不会将准备参数强行固定为执行参数，也不会绕过唯一 Plan、配置更新或资源状态协议。

这是一项针对已审核固定源的迁移优化，不是自动改写任意新 provider 的通用规则。CPU 数值、全部 dtype/stride/alias、跨重载和生命周期矩阵、NVIDIA 空输出及 45 个设备函数字节比较、全部旧协议测试和同源性能复测仍是新制品验收要求。单元测试通过不等于性能资格通过。
