# 旧对象 setter 与 const 无 Handle 执行的实测差异

这是公共对象协议探针，不是性能测试。旧 SDK 为 `legacy-sdk-r2/sdk`，核心 SHA256 为 `28b6b61a66fa83688a79a613b33ddaf69b56e9acc9b7da2685d9666742e9ac1a`；候选为 `lm-native-a100-r5/sdk`，核心 SHA256 为 `b16e53d27be8976ac2cd05f9a773f54bc6820df3a47a450386fdef0a371516a7`。两者编译同一份公开 API 探针，ABI0，CUDA 12.9；各模式使用独立进程。

探针用两个非默认、nonblocking stream，先在捕获外预热 Add，再创建新的实例。输入为 `[1,3]`、`[2,4]`，alpha=2，输出先写为 `[-77,-77]`。在目标 stream 上开始 Graph capture，调用 const `(*instance)(args...)`，结束捕获；同步设备后检查 replay 前输出，再启动 Graph 并核对 `[5,11]`。

| 模式 | 旧 SDK 节点数 / replay 前输出 | r5 节点数 / replay 前输出 |
|---|---|---|
| 新实例直接 `set_stream(target)` | 1 / `[-77,-77]` | 0 / `[5,11]` |
| 新实例仅 `set_handle(handle(target))` | 0 / `[5,11]` | 1 / `[-77,-77]` |
| 先显式 Handle 在另一 stream 执行，再 `set_stream(target)` | 1 / `[-77,-77]` | 0 / `[5,11]` |

六次执行均正常退出，CUDA launch/end-capture 均成功，最终输出均正确。差异是实际执行 stream 与 Graph 捕获内容：r5 的无 Handle 包装调用读取保存的 Handle 或默认 Handle，忽略单独修改的原生字段；仅比较最终数值会漏掉它。

固定旧源码 `src/operator.h:302` 的 `set_handle` 只 Clone Handle，306–312 的 setters 则独立写 stream/workspace 字段；549–555 的显式 Handle 调用同时更新两者，559–560 的 const 无 Handle 调用直接进入 native Key。实测也证明，不能把 `set_handle` 改成同步字段来修复此项，否则会改变另一条旧行为。

固定 LM 源码扫描仅命中 `csrc/execution/submit.hpp:30,166,168,169`，均是 Handle/RuntimeWorkspaceHandle 的 setter。Graph RecordedCall 在该文件 175 行附近通过 `(*instance)(handle,args...)` 执行；未发现直接调用 Operator 实例 setter。扫描结果和该源文件哈希附在本目录。因此此项是已证实的公共旧接口差异，当前证据没有证明固定 LM 走到了该路径。

本轮未修改核心、SDK 或既有证据。`local-integrity.json` 核对归档、同源探针、消费二进制及六个运行结果。此探针只实测 stream 行为；Add 的 workspace 为零，不能据此宣称已经实测非零 workspace setter 的兼容性。
