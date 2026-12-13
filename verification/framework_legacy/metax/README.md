# 沐曦 C500 共享机验证

只使用 20022。12 月 13 日晚，原有两份制品在设备恢复后完成了实测。
两套框架保留原源码和 legacy 调用。训练独占的 10022 未使用。

## 设备恢复及实测

[独立枚举](device/device-status.log)返回 8 张卡，分别选择物理卡 0、2、4 均返回一张，
八张卡 CE 挂起位图均为零。物理卡 4（PCI `0000:32:00.0`）用于短测，
进程限制为该卡可见，程序内使用逻辑卡 0。核对了[设备空闲与释放记录](device/availability.json)。
原先挂起的物理卡 2 另做了[实际计算检查](device/card2-check.log)，两种内存分配方式各完成
9 次 eager 调用，输出指纹与 4 号卡相同，设备图拒绝后普通执行成功，退出后 CE 挂起位图仍为零。

旧、新、新、旧四次分别启动进程。以下用每个进程热样本的中位数按版本取均值，
正数表示耗时增加。均为单卡代表场景的短测。

### InfiniLM

Qwen3-0.6B BF16，batch 1，输入 17 token，16 步 Decode，静态 KV，eager。
每个进程预热 5 次、计时 10 次，固定 CPU 36–39。每次单独同步测量重置，随后准备输入，
请求包括 Prefill 和 Decode。各指标独立取中位数。四次的 17 步 token、logits SHA-256
和执行模式全部一致。两套 wheel 使用相同 RT 和 CCL，实际加载的 Ops 分别为
`8f5e2fc2…` 和 `95dfa965…`。输入与工具见 [wheel 和模型锁](device/lm-inputs.sha256)
和[依赖摘要](device/inputs.sha256)。

| 耗时（毫秒） | [旧 1](device/lm-1-old.log) | [新 1](device/lm-2-new.log) | [新 2](device/lm-3-new.log) | [旧 2](device/lm-4-old.log) | 变化 |
|---|---:|---:|---:|---:|---:|
| 重置 | 5.879 | 5.876 | 5.604 | 5.726 | −1.08% |
| Prefill | 5.823 | 5.824 | 5.771 | 5.801 | −0.25% |
| Decode | 78.552 | 75.396 | 74.788 | 79.552 | −5.01% |
| 整请求 | 84.382 | 81.229 | 80.545 | 85.343 | −4.68% |

### InfiniTensor

原版和本次重编的 ATen 配方使用同一 RT。实际加载的 Ops 分别为 `e919f7a5…` 和
`34b08569…`。[旧版](device/old-expanded.log)与[新版](device/tensor-expanded.log)
在两种内存分配方式及九个扩展算子上的输出摘要相同。
[旧版循环](device/old-cycle.log)和[新版循环](device/tensor-cycle.log)的两个 FP32
计算图分别运行 100 次，每图切换形状 19 次，20 组输出摘要逐组一致。
固定 RT 拒绝设备图捕获，检查了拒绝后输出未修改、后续 eager 仍可执行。

[计时程序](device/tensor_timing.py)复用[公共用例](device/probe_infinitensor_metax_aten.py)，
固定 CPU 39，各图预热 32 次，随后 512 次逐次测量 `graph.run()` 和设备同步。
计算图含 Identity、Reshape、Matmul、ReLU；归一化图含 BatchNorm、Identity、MaxPool。

| 耗时（微秒） | [旧 1](device/tensor-abba-1-old.log) | [新 1](device/tensor-abba-2-new.log) | [新 2](device/tensor-abba-3-new.log) | [旧 2](device/tensor-abba-4-old.log) | 变化 |
|---|---:|---:|---:|---:|---:|
| 矩阵乘与激活 | 68.194 | 68.785 | 68.375 | 68.128 | +0.61% |
| 归一化与池化 | 102.257 | 104.411 | 101.031 | 102.336 | +0.41% |

## 主机端已通过

- InfiniTensor `703596a9` 使用[原 CMake 和 legacy 选项](consumed-sdk.log)重编。
  [构建前](source-before.log)和[构建后](source-after.log)的 997 份输入清单一致。
  已[导入新 backend](host-import.log)，[框架](consumer.sha256)和[SDK](expected.sha256)
  的指纹单列。该平台的固定 RT 原有图捕获限制保留。
- InfiniLM `1b005e15` 的[固定源码和依赖归档](stage-report.json)核对通过。
  初始打包工具需要更高版本 glibc，实际采用已有环境中可运行的
  [xmake 3.1.2](build-tools.txt)和原仓库的目标完成重编。
  [构建记录](report.json)显示 446 个受保护 LM 文件零改动。原 wheel 打包成功并隔离安装，
  [Ops、RT、CCL](wheel-check.log)与组装输入一致。
  [主机加载](host-with-flash.log)确认使用 wheel 内的库和固定 FlashAttention。
  该 Python 环境提示缺少 NumPy，未影响原生扩展导入。

## 恢复前的故障记录

管理工具能看到 8 张卡。绕开 InfiniOps、InfiniLM、InfiniTensor 和 Torch，
直接加载固定的 MACA 运行库并调用 `mcGetDeviceCount`，在
[短测](native.log)和[独立 75 秒复查](native-long.log)中都超时，退出码 124。
[最小 C 程序与驱动记录](driver-check.log)进一步定位到物理 2 号卡，PCI 地址
`0000:0e:00.0`，对应驱动节点 4，CE 的挂起位图为 `0xffff`。
只选物理 4 号卡时，运行库 12 秒内仍打开这个节点的状态文件 96,067 次。
改按 PCI 排序且只选 0 号卡，6 秒内仍打开 49,751 次。两次均超时。
可见设备设置未能隔离这次枚举问题。这里没有判定硬件故障的最终原因。

本次沿用的构建目录为 `/tmp/ops-fw.YHX52nN0/fw-tensor` 和
`/tmp/ops-fw.YHX52nN0/fw-lm`，如临时目录被清理需重新构建并核对指纹。

## 12 月 13 日复查与单卡维护

北京时间 21:36 复查，驱动 3.6.11，MACA 3.5.3.18。管理工具列出 8 张可用卡，
两次检查均未列出用卡进程。2 号卡的 CE 挂起位图仍为 `0xffff`，其余七卡为零。
在两次独立的 4 秒测试中，限制可见卡为 0 和 4 时，进程分别打开
`nodes/4/status` 32,195 和 31,510 次，均超时。厂商事件查询未列出 PCIe、DBE
或 MMIO 事件。以上定位到初始化等待的设备，无法据此判断最初挂起的诱因。

在共享节点上，先取得维护窗口，停止新任务准入并确认没有用卡进程。
管理员先执行以下只读检查，按 PCI 地址核对卡号和驱动节点，重启后编号可能改变。

```sh
hostname
mx-smi -L
mx-smi --show-all-process
node=/sys/devices/virtual/mxcd/mxcd/layout/nodes/4
cat "$node/location" "$node/status"
mx-smi -i 2 --show-event all
```

本次对 `0000:0e:00.0` 执行 FLR 时返回 `Resource temporarily unavailable`。
随后复查时节点已恢复，没有足够记录判断是哪一步解除挂起。无需再次复位。

等待设备重新上线后，核对 PCI 地址、CE 挂起位图归零和进程状态。
普通用户重新运行[最小程序](driver-check.log)，检查返回码为 0 且设备数与可见范围一致。

```sh
env MACA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/opt/maca/lib timeout 15 /tmp/ops-fw.YHX52nN0/check
env MACA_VISIBLE_DEVICES=2 LD_LIBRARY_PATH=/opt/maca/lib timeout 15 /tmp/ops-fw.YHX52nN0/check
```

若复位失败或仍然超时，保留前后状态，交由管理员查看内核日志并安排下一次维护。
