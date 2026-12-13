# 昇腾 legacy 框架验证

## InfiniTensor

[构建目录和原框架的 997 个文件](tensor-source-check.log)核对后与 A100 源码清单一致。

昇腾 910B2C，CANN 8.2.RC1；InfiniTensor 固定源码 703596a9，原框架代码未改。新 SDK 从 552c83a 对应源码构建，libinfiniops.so SHA-256 70622952b8a4f25472328dccd57a5594f20ee6829f263070c07ca15fc6807cff。新框架以 ABI1 重编，libInfiniTensor.so SHA-256 d2216c53e810870700e6f69b7778d7741b8ab08691837bdff5aecd6ca689659d。两臂加载相同 RT SHA-256 90a5c843c59cc6161fa69da9150cdd9b37902530c3ee3e0e58b50edd6753d221。

物理卡 8、CPU 27。原有 BatchNorm + MaxPool FP32 [1,2,4,4] 测试，每臂 256 次同步 eager 与 256 次图重放；输入更新后的图重放也校验。顺序旧/新/新/旧，eager 每次 66.76/65.10/63.79/65.52 微秒，图重放 44.77/45.05/45.48/46.74 微秒。四臂正确性通过；卡已释放。旧臂使用已编译框架，新臂为同源码重编，短样本不代表完整模型或正式性能签收。四份原始日志分别命名 tensor-old-1、tensor-new-1、tensor-new-2、tensor-old-2，内含实际加载文件及哈希。

旧二进制与新 SDK 直接组合时，InfiniTensor 于 NativeBatchNorm provider 资格检查中段错误；完整重编后同场景通过。InfiniLM 旧 wheel 直接组合新 SDK 在导入时缺失旧 OperatorFactory<Fill>::Make 符号，详见 lm-old-binary-new-sdk-error.log；不能视为源码重编后的结果。原版旧 SDK Qwen3 0.6B 的实际基线见 lm-old.log。

## InfiniLM

InfiniLM 固定源码 1b005e15ad3a0f965935a645d46f3b69abe12314，构建前后五个上游项目源码完整性检查 changes={}；构建工作源 1799 项的 manifest SHA-256 为 61b111af0365e7f584b9ea622f3638792469c84b28cd76838c2bf048b2f59493，详见 lm-build-report.json。新 wheel SHA-256 为 471c70e2de9e46b329e16afc2e7ef77249c5a5daf6abee4b9473d594787e943b；原框架未改，ABI0 重编。

物理 2 卡，Qwen3-0.6B BF16，batch 1，17 输入、16 decode，eager，五次预热后每臂 10 次请求中位数。短 ABBA 旧/新/新/旧：prefill 52.039/52.867/52.178/52.908 ms；decode 109.829/109.937/109.087/109.050 ms；总请求 161.865/162.598/161.689/161.895 ms。每臂生成 token 与 logits 摘要匹配冻结参考；设备已释放。四臂记录 lm-rebuilt-old、lm-rebuilt-new、lm-rebuilt-new-2、lm-rebuilt-old-2。只代表该小样本，非正式统计性能签收。

实际加载旧/新 InfiniOps SHA-256 分别为 f71d624ef6117dfd3308781861aaae126e1612bdf9d63111ea299c9c85c12350 / 3dccce2619d7d3d5bc71ba250ad8d1035f1b1aae81adedd161485ceba0b962cc；旧/新 InfiniLM runtime 分别为 57c563ed9e377f8184483cf14e977af430c646baddb66ac94b3c92d868676f52 / 31a6e78459fd1247c2425731aa9194e67cce494f597b7b3249d0492fba363ba9。两臂 RT bbe7aee2d03713b9fa5dabc8a14d60796b56600eb1df3a1cf492c930c5c47f92、CCL 3aa19a85253cdcef735ba797ec49ea7bbff7a7b9bb9517e9b65428870f329f66 相同。

同条件第二轮复测 ABBA（旧/新/新/旧）：reset 中位 10.982/11.289/11.286/11.257 ms，request 中位 161.409/161.922/163.191/162.264 ms，每臂10次。四臂输出匹配冻结摘要，设备释放。各臂原始记录为 lm-repeat-{old-1,new-1,new-2,old-2}.log；不覆盖第一轮。reset 在 screen_latency 中独立同步计时，随后构建请求输入并调用 timed_request 才开始 request 计时；request 包含 prefill 和 decode，不含 reset 或其后输入准备。两臂中位数简单平均旧→新为 reset 11.1195→11.2875 ms、request 161.8365→162.5565 ms；短测结果不足以作统计结论。
