# 配置对象协议：旧 SDK 校准与 r7 差异

这是公共安装 API 的同源协议测试，包含 CPU 9 项和 A100 GPU 6 项；不授予性能、全模型或全部参数域资格。固定旧 SDK 的最终 15 项全部通过，r7 的 15 项对照为 CPU 3/9、GPU 0/6。r9 修复尚未在本归档中验证。

最终源码 `tests/test_lm_config_protocol.cc` SHA256 为 `51d5517192ac4e4ab18199b1c788f712ad3444dcab3435b775d5061a519bf6ee`，与 [attempt-5](attempt-5/report.json) 完全相同。主程序强制 CPU=9、GPU=6 的用例数量，减少用例不能得到 PASS。CPU-only 编译不需要 CUDA 头；GPU 使用 `INFINIOPS_TEST_CUDA=1` 及同源 `lm_nvidia_fixture.h`。

| 记录 | CPU | GPU | 含义 |
|---|---:|---:|---|
| 固定旧 SDK，attempt-4 | 9/9 | 6/6 | 与 r7 对照的完整 oracle |
| r7，attempt-4 | 3/9 | 0/6 | 精确失败原因见逐项日志，不能交付为对象协议兼容 |
| 固定旧 SDK，attempt-5 | 9/9 | 6/6 | 只新增固定计数门禁后的最终源重新校准 |

旧 Ops SHA256 为 `28b6b61a66fa83688a79a613b33ddaf69b56e9acc9b7da2685d9666742e9ac1a`，r7 为 `ed94c43e52a60e4e16698afe4ec5e3a00ee7f553b142dcabdb5f51c0aa622eab`。两者使用相同 RT `978ac21c8a2f5c9406a41c870cc4ba8835aa32abf8713328145507a7d7ccf39a`，制品运行前后字节未变。实际 GCC 13.3、C++17、ABI0、CUDA 12.9 编译命令、ldd、退出码和每程序日志均保留。未改 SDK、LM 或 kernel。

测试锁定的旧协议：

- `CanMake` 不 Clone，并传播配置查询中的异常；只有真正的不可构造返回 false。
- `Make` 使用原配置选择并构造，然后 Clone 一次。自定义 Clone 可以改变动态值，因此提前 Clone 不等价。
- `set_config` Clone 一次，成功后立即释放旧所有者；异常保留旧值，空 Clone 清空；不重选实现、不重跑构造期资格查询。
- GEMM 每次执行读取保存的配置：半精度输入切到 FullFp32 必须以原精确错误拒绝且不写输出。full/short/const 无 Handle 路径、恢复、调用方死亡后的所有权和实例/静态 Call 隔离均有检查。
- TopkSoftmax 的 softcap/min_sum 在构造时读取。测试令原 softcap=0、Clone 的 softcap=1；旧结果为 host oracle 的约 `0.731059`，r7 为约 `0.507756`。setter 不应改已经构造好的 softcap；新建实例才使用新配置。
- 自定义 Config 的静态 Add Call 在旧版 miss 时 Clone 一次，hit 不 Clone。当前 r7 提前在 cold Call 的额外 Clone 处失败；其未知 Config 禁用缓存的代码边界也需修复后由同一用例继续检验，不能宣称此归档已动态观察到后续 hit。

GPU 数值参考独立从 host 数据计算；GEMM 使用精确可表示小矩阵，Topk 使用独立 softmax/softcap 公式。异常要求具体类型和完整 sentinel/原生消息，失败调用同时检查输出未被写入。生命周期断言用弱所有者引用，不读取 provider 私有头或裸指针。

历史尝试完整保留：attempt-1 旧 SDK 编译指出 `Call(Handle, ...)` 必须显式提供 Config，测试随后按原 API 修正；attempt-2 的异常 setter 断言错误地假设初始 owner 只有一个，被 r7 的双 Clone 干扰，attempt-3 改为精确比较 setter 调用前后状态，单独的 Make 一次 Clone 断言仍保留；attempt-3 新增构造期 Topk 配置，attempt-4 新增查询异常传播，attempt-5 仅增加固定数量检查。没有根据候选输出改变数值 oracle。

原始归档 [evidence.tar.gz](evidence.tar.gz) 为 366,523 bytes，SHA256 `35f0f468fa3fa18ba565b37ade20d478fec03035d0d4e3f7139cd08cb8bc1627`。已安全提取并校验 [SHA256.json](SHA256.json) 的全部 56 个原始文件；本说明为归档后的审计说明，不改写原记录。
