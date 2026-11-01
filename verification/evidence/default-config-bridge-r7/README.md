# DefaultConfig 两类拒绝的旧版对照与新桥验证

只改变生成桥的错误分类和文本：先检查设备是否启用，再检查该设备是否有 active implementation，最后才允许返回 Automatic。算子支持范围、注册、内核和缓存键未改。

同一份仅使用公共 `ops.h` 的 C++17/ABI0 探针检查两项，不分配 GPU 内存、不执行内核：

| 调用 | 固定旧 SDK 预期 |
|---|---|
| `Add::DefaultConfig(kCambricon)` | `operator device is not enabled` |
| `UpsampleBicubic2d::DefaultConfig(kNvidia)`，该 API 没有实现 | `operator has no active implementation for this device` |

三种构建均真实编译并运行：旧安装 SDK 两项匹配，退出 0；冻结 r6 SDK 两项均返回 `no active legacy provider for ...`，探针按预期退出 1；新生成的完整 Add/Bicubic 桥源码临时编入消费程序、链接 r6 基础库，两项匹配，退出 0。

**第三种构建只证明新生成桥的机制，不是最终安装 r7 SDK 的验证。** 它在独立目录以 executable definitions 链接新桥，没有覆盖或修改 r6 库。最终 r7 安装后仍需运行同源用例；共享资源协议测试已包含这两个验收项。

代码生成测试同时遍历全部 53 个类，断言禁用检查、indices 查询、空实现拒绝、Automatic 返回的先后顺序；5/5 测试及 Ruff 检查通过，63 个重载身份/hash 不变。

`default-config-r7-input` 保留同源探针、runner 和完整生成输出；`default-config-bridge-r7` 保留每个构建命令、日志、二进制、ldd 和实际核心库哈希。`local-integrity.json` 核对归档、消费二进制、新桥及全部生成文件与本地逐字一致。

生成器 SHA256：`3033640e73c6cc4c0d504afb394bbc351d04f490953ae244ad69a5160bfd1826`。归档 SHA256：`d03e3ffb0f89631449fe89f5bc221dc02cfa4a7480eb8ef12ac43ba83f9c0913`。
