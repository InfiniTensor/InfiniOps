# 海光框架验证（2026-12-13）

InfiniTensor 固定源码 703596a91fc20288d0cb17bd1993b011721ef378 原框架曾使用未更改源码重编，构建记录 /root/infiniops-unified-revision3-tensor.WWsdpYOF/framework-controller.py；框架库 SHA256 dd334e6d5011c971976cf79053fab5ac232857baafd939e882fabf5f4c845449。所用 SDK 与本轮构建二进制相同，SHA256 99254b6717a3423c8d15ff3748b19195cfc10b8f3b0aa40b1e5aac41fb0a6f1d。本轮该框架加载新 SDK 的 graph_capture 11/11 通过，日志 /tmp/ops-target.g3XMeK3T/graph-current.log，原样 shell 末尾多余 CR 引起外层退出 127，测试自身通过且设备释放。

原 legacy SDK SHA256 e7c1d2ad928c3124a7282178501214cfe71e2138fc0661f207ee6a9c62161b1c；同框架、同 RT 的 FP32 RMSNorm/reshape/RMSNorm 微场景，每臂预热 32 次，计时 512 次，ABBA 每臂中位数（微秒）：

| 轮次 | 旧 graph | 新 graph | 新 graph | 旧 graph | 旧 eager | 新 eager | 新 eager | 旧 eager |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 27.1805 | 27.460 | 27.170 | 25.850 | 40.410 | 39.7605 | 39.861 | 40.201 |
| 2 | 27.840 | 26.840 | 27.270 | 27.5505 | 40.530 | 39.681 | 40.051 | 40.440 |

逐臂独立进程验证了计算结果、/proc/self/maps 和 SHA，持设备锁并检查空闲及释放。样本及完整映射分别在 /tmp/ops-target.g3XMeK3T/framework-perf-legacy-abba/、/tmp/ops-target.g3XMeK3T/framework-perf-legacy-abba-repeat/。短样本存在噪声，不能外推整模或作为正式性能签收。

另与 RC1 SDK 864657dbf88ba23f0fb3d795c6b52c2cbb569e23d8804c22ac827c479d21c31f 的同条件一轮对照保存于 /tmp/ops-target.g3XMeK3T/framework-perf-abba/。

InfiniTensor 安装头文件对比：旧框架编译所用 SDK 与本轮 SDK 的 legacy 公共头相同；差异为新增 experimental/device_target.h、修改 experimental/tuning_snapshot.h 和三份 testing 头。从 [Ninja 的实际依赖](tensor-consumed-headers.json)中提取了编译时使用的 44 个 SDK 头，逐字节相同。另核对了[原源码目录的 997 个文件](tensor-source-check.log)。

## InfiniLM 前期对照，复用配套框架

原始基线为旧 SDK 5206d6b9552ce6f406b4ee24fd1d2915a93c3db7194319b0bdaf405a7139c76a、框架扩展 5139d3e17ef4ced22a1e080d995944c4948747013ebdf28963d4b628a8bb64b5；候选 SDK 1649501040165646f58a79ccbd4e6ac4c7ddacc64e00f61e3085e648e29b0677、配套框架扩展 71226ea1a6f748c82e2f86d52845f8d3bf0534a01bdfabd4d30caaae4b67b571。两臂框架为同固定源码不同构建；设备真实运行 tiny Llama FP32 batch1、输入 1 token、输出 4 token，5 预热及 30 次测量，同步计时；ABBA 几何均值候选相对旧 reset -1.27%、prefill -1.84%、decode -1.64%。逐臂 logits SHA 均 b9c06b91c53dcc80c99dac15e2ee7b8a7bc70abb04766c51019094e93145a300；设备锁与释放、映射指纹均检查。原始样本见 lm-legacy-abba.json，仅单轮小模型诊断。

原版框架直接替换新 SDK 的另一尝试在导入阶段因旧 Fill 工厂符号缺失而失败；因此新 SDK 需要配套重编，不能声称旧二进制直接替换兼容。基于 RC1 框架二进制，只替换旧 RC1 SDK e6b5f2b6… 到新 SDK 的另一次 ABBA 分别为 reset +1.35%、prefill +0.27%、decode +0.36%，详见 lm-rc1-abba.json。

## InfiniLM 最终重编结果

使用本轮 SDK 164950… 与固定原源码生成 wheel e0d98ed69625b1edc4ece0571bf3a1e36ed3661dcd020ee2330d1940b59e4ce0，扩展 dc1fbc0d9a98172c166bd2d77073421af6cfec2c3a130018d0404b82d9348a60。源码 1799 项、122 生成文件校验及 SDK 内容见 lm-build-report.json。与原版 legacy 同 tiny Llama ABBA 条件，候选相对基线 reset -1.03%、prefill -1.56%、decode -1.31%，输出及加载 SHA 校验通过；完整样本见[重编实测](lm-rebuilt-abba.json)。单轮小模型结果不可外推整模。
