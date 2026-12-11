# 独立安装 SDK 混合 CUDA Graph 消费者

只包含标准 C++、CUDA Runtime 与公开 Infini 头，独立 `find_package(InfiniOps CONFIG)` 消费安装版。不会访问宿主仓库私有头或导入 provider 对象，不改变产品、LM Graph policy、slot 或默认实现。测试并不授予性能或所有算子的 Graph 资格。

固定链为 NVIDIA float32 `Gemm(FullFp32, slot 0) → RMSNorm → Add(slot 0)`，同线程、同设备 context、同一非默认 stream，形状 `[3,8] × [8,16]`。RMS 有三种明确模式：

- `legacy`：旧 Call/Make 家族的预备实例，RMS slot 0；相同源可以编译旧/新 SDK，完整 720 个浮点观测逐位比较。
- `modern`：候选公开 canonical RMS Plan，用安装宿主的固定 device default。
- `external`：同一个安装宿主全局 Registry 中显式指定的 RMS provider ID；需另行准备已经聚合外部源码包的 SDK。消费者不偷偷注册额外实现。未执行此模式必须写 PENDING，不能将另一候选的历史外包测试算入当前候选。

每种模式分别运行 Relaxed 与 ThreadLocal capture，和两种旧实例调用形式：`saved-fields` 在捕获前预热并绑定 Handle，捕获时使用 const 无 Handle 调用；`explicit-handle` 保持 LM 式非 const 显式 Handle 调用，允许原协议的 host Clone。零 Clone 仅是前一种路径的测试断言，**不是所有可捕获算子的通用要求**。两种模式都禁止工作区回调、device allocation/free graph 节点、host/child graph 替代以及失败后重试。

准备、工作区、cuBLAS warmup 在捕获前。捕获后输出仍是 poison；读取实际 graph nodes，逐段要求真实 kernel，并验证 Gemm→RMS→Add 可达依赖。三次 replay 在相同地址放入不同数据，独立 host 数学 oracle 检查中间及最终输出，输入保持原样。捕获后修改 host alpha/eps 不改变图中的标量；同一个 Plan 在 eager 调用重绑另一组地址，也不改变旧 GraphExec。现代 RMS epsilon 属于准备时 attrs，与 legacy 执行期 epsilon 规则分别验证。

GraphExec 最后一次完成并销毁后才释放 Plan、工作区与 tensor backing。异常路径同样先结束捕获/完成在途工作；不 enqueue 后回退再执行。全程不测试跨流 fork/join、图更新、并发复用、CPU host replay、collective、KV/RNG 或动态 shape，这些仍是独立验收项。

## 构建和运行

候选 SDK 使用导出的 ABI，不额外补宏：

```sh
cmake -S tests/installed_graph_consumer -B /fresh/consumer \
  -DCMAKE_PREFIX_PATH=/candidate/sdk -DGRAPH_ENABLE_MODERN=ON
cmake --build /fresh/consumer
ctest --test-dir /fresh/consumer --output-on-failure -j1
```

固定旧 SDK 尚未导出 libstdc++ ABI，单独加 `-DGRAPH_LEGACY_ABI0=ON`；该选项对已导出 ABI 的候选主动报错。CUDA Toolkit 至少需要提供 capture-info-v2 和 memory graph node 枚举；当前验证目标为 CUDA 12.9 / A100，不声称跨 Toolkit 验证。

`run.py` 要求 fresh work 目录及候选安装 DSO SHA，保存每条 configure/build/run 命令、日志、source/binary/loaded SDK 哈希，并对四组 legacy 输出做逐位比较。源码及旧 SDK 均不改动。输出 `MIXED_GRAPH_PROTOCOL_VERIFIED` 也不代表性能放行。`compare.py` 拒绝缺少任一阶段、重复观测、缺少依赖/协议标记的日志；只有 PASS 字样不能通过。

负控一：移除 RMS enqueue，必须在 capture 阶段因缺少 RMS kernel 拒绝，不执行图。负控二：不存在的 provider ID 在任何计算 enqueue 之前拒绝，不重新选择默认 provider。CMake 单独检查退出码及精确原因，编译错误或任意异常不能代替负控通过。
