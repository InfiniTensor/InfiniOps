# Add 执行参数 ABI 受控实验

这是独立实验，不修改或替换 r7 产品，不授予发布资格。范围仅为固定 native Add 的完整显式输出重载，回答：准备阶段已保存元数据后，执行阶段反复按值复制 RT TensorView 有多少成本。

## 不变量

- 使用冻结 r17 源包、r7 安装头、原 Registry/Plan/Facet/资源与 Clone 协议；无旧 Ops 动态库、旧 Factory 或另一套缓存。两实验 DSO 共用同一份 `runtime.o`、`registry.o`、生成的 `compat_add.o` 字节。
- 两个 DSO 的唯一区别是 provider TU 的 `EXPERIMENT_BORROWED=0/1`。控制组 Input 为原 RT TensorView，借用组 Input 为指向 `const TensorView` 的一个指针。构造器仍按原签名接收 Tensor，原 Add 基类与 CUDA buffer 继续拥有全部准备元数据。
- `generate.py` 对固定 native CPU/CUDA Add 做有次数上限的文本变换：类和构造器改名、执行函数改名为 `run`、执行形参改成 Input、CPU Compute 形参同样改成 Input。计算体逐字相等检查，保留 OpenMP、数据类型分派、精度、CUDA kernel 和启动参数。
- 原公开 virtual `operator()(Tensor, Tensor, double, Tensor)` 仍存在；只有完整重载的私有 facet 直接调用 `run`。短重载沿原 Key 默认 alpha=1 路径。此实验没有测量短重载性能。
- BorrowedTensor 不保存到任何对象，只在同步主机调用期间存在；CUDA 设备只收到原来就使用的数据指针及构造时保存的设备元数据，完全不接收这个主机代理。
- 两实验 DSO 提取出的全部 CUDA cubin 必须逐字相同，否则拒绝开始性能测量。CPU 计算体逐字相同，未把 OpenMP 换成普通循环。
- `compare_device.py` 另将真实冻结 r7 产品和两个实验 DSO 的 60 个 AddKernel sm80 指令 section 逐个提取并比较，已确认名称集合和所有机器指令字节完全相同。

## 复现

Linux、CUDA 12.9、A100 sm80、C++17、ABI0。先从校验过 SHA256 的 r17 归档解包一份独立源目录。不要使用已经变化的工作树代替它。

```bash
python3 run.py \
  --source /isolated/r17/InfiniOps-next \
  --sdk /frozen/lm-native-a100-r7/sdk \
  --cuda /usr/local/cuda-12.9 \
  --work /fresh/add-abi-run \
  --screen
```

work 必须不存在，失败保留日志与 FAIL 报告，不能覆写。省略 `--screen` 仍真实构建两个 DSO 并执行三组 CPU/GPU 正确性程序。脚本校验冻结产品 DSO、基准、runner、生成器及全部安装 Core 头；调用原固定源完整性验证器。代码生成的 public 头必须逐字等于 r7 安装头。

正确性覆盖 CPU 广播、非连续 stride、输入只读、live alpha、full→short、Clone 次数、无 Handle 保留所有权，以及 rank 10 原准备视图/容器/缓冲区销毁后，用新地址重新执行。GPU 覆盖广播、准备视图销毁、live alpha、short 默认和非默认 stream 的单节点 Graph 捕获/重放。仅这些输入被实测；没有把它表述为所有 dtype/布局的完整资格证明。

性能继续使用冻结的 `tests/bench_lm_call.cc` 和 `screen_lm_call_performance.py`，固定 Add64、OMP=1、CPU0、GPU0、原 warmup/样本/指标，各 10 对 AB/BA。执行两项对照，各含 CPU/GPU：

1. control→borrowed，隔离私有执行参数 ABI。
2. 真实 r7 产品→control，量化最小 DSO 本身造成的差异。

原 runner 的 legacy/candidate 字段只是两个输入槽；在这里分别对应上述箭头前后的组，不表示加载了旧 SDK。两项对照没有做直接 r7→borrowed 配对，不能将两个比例简单相乘当成直接测量。

设备指令额外核验可独立复现，不执行 GPU 任务：

```bash
python3 compare_device.py --cuda /usr/local/cuda-12.9 \
  --product /frozen/lm-native-a100-r7/sdk/lib/libinfiniops.so \
  --control /fresh/add-abi-run/control/sdk/lib/libinfiniops.so \
  --borrowed /fresh/add-abi-run/borrowed/sdk/lib/libinfiniops.so \
  --output /fresh/add-device-comparison
```

## 已完成的 r1 实验

原始证据在 `verification/evidence/add-execution-abi-r1`，包括六次正确性运行、四组各十对原始数据、逐命令输出、独立 DSO/消费者、cubin、变换清单和 hash。240 次测量输出全部通过独立 golden。归档 SHA256 为 `fd87c9e5dead80c02211ae51fa6da0f260d716cf3de49c2ea56f6d1b4d0543a5`。

后补的实际产品设备指令核验单独保存在 `device-product-comparison/`，未改写原测量，补充归档 SHA256 为 `0eb13fdb2a42975f42ef08f6537923de27dff61cc095636ed3ce8269a433008b`。

Git保存完整的`device-product.tar.gz`及其审计记录；原始解包目录被忽略，因为cuobjdump生成的长符号文件名会超过Windows检出路径限制。当前工作区原文件仍保留，未删除或改写；新checkout需要先将该归档安全解包到ignored缓存再逐文件核验。

|指标|borrowed/control 配对中位比|control/r7 配对中位比|
|---|---:|---:|
|CPU Call 完成|0.91014|0.96589|
|CPU prepared 完成|0.89207|0.97851|
|GPU Call 批量 host 提交|0.97634|0.99332|
|GPU prepared 批量 host 提交|0.97182|1.00455|
|GPU Call 逐调用同步完成|0.98319|0.99504|
|GPU prepared 逐调用同步完成|0.99215|1.00257|

CPU borrowed/control 的 bootstrap 95% 几何均值比区间：Call `[0.89110, 0.92120]`，prepared `[0.87824, 0.91276]`，两项均十对全部更快。实验支持“按值执行视图复制有可测成本”；最小 DSO 也有约 2–3% 的 CPU 差异，不能把产品全部开销归因于这一项。GPU 收益小于 CPU，完整分布和离群值保留在原报告，没有删除慢样本。

## 迁移成本及剩余边界

该改动应属于 provider 私有执行适配，不需要改变 public Tensor ABI、Registry 契约或准备对象语义。固定 Add 只需两个有界源码变换和一个借用代理，已验证可以不改算式/设备代码取得收益。当前生成器明确绑定 Add 结构，遇源变化会拒绝；它不是能自动改写所有算子的通用转换器。

向其他 provider 扩展前，逐一确认：执行参数是否被保存/异步引用、容器/optional/列表的生命周期、native 子算子调用是否重新构造 RT 视图、正式重载及短默认语义、准备期资源所有权、线程与 Graph 约束。可能需要 provider 显式声明 prepare/execute 参数协议并生成适配器，不能靠文本替换批量授予资格。

若采纳，应先在另一个全量产品候选只启用 Add 私有适配，再运行所有公共/资源/39 规则矩阵、固定 LM 139 TU 与模型对照及原旧/新性能配对。r7 保持冻结；本实验结果不解除 release blocker，也没有把新性能机制扩到其他算子。

证据 `input/` 保留实际执行版本。交付脚本仅在完成后移除了未使用的 `shutil` import；provider、生成器、正确性源码与实测版本逐字相同。
