# 沐曦 C500 共享机验证

只使用 20022。没有使用训练独占的 10022，也未重置设备。
Ops 的两个固定配方均从本轮源码构建成功。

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

## 设备验证未完成

管理工具能看到 8 张卡。绕开 InfiniOps、InfiniLM、InfiniTensor 和 Torch，
直接加载固定的 MACA 运行库并调用 `mcGetDeviceCount`，在
[短测](native.log)和[独立 75 秒复查](native-long.log)中都超时，退出码 124。
[最小 C 程序与驱动记录](driver-check.log)进一步定位到物理 2 号卡，PCI 地址
`0000:0e:00.0`，对应驱动节点 4，CE 的挂起位图为 `0xffff`。
只选物理 4 号卡时，运行库 12 秒内仍打开这个节点的状态文件 96,067 次。
改按 PCI 排序且只选 0 号卡，6 秒内仍打开 49,751 次。两次均超时。
可见设备设置未能隔离这次枚举问题。这里没有判定硬件故障的最终原因。

待节点维护后，先在 20022 运行上述独立检查，确认枚举成功，再用同一批制品补测
InfiniTensor 与 InfiniLM。构建目录为 `/tmp/ops-fw.YHX52nN0/fw-tensor` 和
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

仅当主机为 `qiyuan-6b9c`、卡 2 和驱动节点 4 仍对应 `0000:0e:00.0`，
并且挂起仍存在时，由管理员按本机 `mx-smi(1)` 手册执行一次
`sudo mx-smi -i 2 --flr`。该命令需要 root，可能使设备上下文失效。
此处记录的是待执行的恢复步骤。不要自动重试、重载驱动或重启共享机。

等待设备重新上线后，核对 PCI 地址、CE 挂起位图归零和进程状态。
普通用户重新运行[最小程序](driver-check.log)，检查返回码为 0 且设备数与可见范围一致。

```sh
env MACA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=/opt/maca/lib timeout 15 /tmp/ops-fw.YHX52nN0/check
env MACA_VISIBLE_DEVICES=2 LD_LIBRARY_PATH=/opt/maca/lib timeout 15 /tmp/ops-fw.YHX52nN0/check
```

若复位失败或仍然超时，保留前后状态，交由管理员查看内核日志并安排下一次维护。
枚举恢复后再补两个框架的真实设备运行和对照，不以管理工具显示 Available 作为通过依据。
