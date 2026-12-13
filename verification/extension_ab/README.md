# 仓外扩展改造的性能和功能对照

本次比较 `InfiniOps-next` 调整前后的同一组现代算子。基线为开发版本
`779b1e7` 对应的 SDK 代码。实机构建使用干净检出 `dbaa91c`，
两个提交间只变更了文档与昇腾验证文件。候选为在同一底本上应用本轮工作区差异。
没有对比 master、旧业务 SDK 或全量模型。测试设备是共享服务器上的空闲
A100-SXM4-40GB。两边均使用 CUDA 12.9、GCC 13.3、SM80、Release、ABI 1，
保留 legacy，选用默认 CPU Add、`nvidia.cuda.add_v2` 和 `nvidia.cuda.rms_norm`。
本次未启用完整 LM 或 Tensor 产品配方。

## 计时方法和结果

[计时源码](main.cc) · [交替执行脚本](compare.py) · [16 个进程的原始结果和制品 SHA](a100.json)

同一卡、同 CPU 亲和性、同 RT，四轮 ABBA。每个进程、每项先预热 100 次，
再测 9 组各 1,000 次，取每组总耗时除以次数后的中位数。非默认流在组末同步，
包含主机提交和批量完成时间，不含输入输出传输。准备项含对象销毁。
Graph 只测已实例化图的重放。每个进程检查加载路径、两个实现 ID、捕获能力和数值。
第一次尝试时空闲检查仍显示上个进程的利用率，故在一个基线进程后中止并丢弃这轮。
完整测试每次留 1.5 秒等待利用率采样窗口更新。

表中为 8 个相邻基线与候选配对的延迟比中位数减一，正数表示更慢。
原始文件还提供两臂各自的绝对耗时中位数，两者相除与配对统计量不必相等。

| FP32 项目 | 1 × 4096 | 128 × 4096 |
|---|---:|---:|
| AddV2 准备与销毁 | +0.437% | −0.172% |
| AddV2 functional 即时调用 | −0.849% | −0.528% |
| AddV2 复用 Plan | −3.512% | −0.830% |
| RMSNorm 复用 Plan | +0.741% | −1.364% |
| 两个 Plan 连续调用 | −7.221% | −1.105% |
| 两算子同一张 Graph 重放 | +0.642% | −0.121% |

未观察到超过 3% 的中位退化。单行连续执行有波动，不主张有提速。
样本适用于改动筛查，不提供全模型或其他平台保证。两侧完整 DSO 的哈希不同，
但下列代码指纹一致。后续 CMake 和仓外消费样例整理后再次构建的候选 DSO
仍为 `7b0c64d0de417bb3ec05154dcac9716d0917bd605d819f1a17f17b730ce5ac29`。

| 检查对象 | 两边相同的 SHA-256 |
|---|---|
| SDK 主机 .text | `756f5bb00d4c1dc8511f473c2b9d22c294c21b54de155eff92f566ddca09bde7` |
| cuobjdump -sass 输出 | `5ad9468cb1327affd13cf4c183e2ffcd2d47c7ef65a4835988306a3ab2db3532` |
| 计时程序 .text | `5404efcfd5692e09f68409b37a48e01486469f1121c5b739afb02adb3a7c88ad` |

## 功能与隔离

- Linux CPU 的 `tools/check_cpu_base.sh` 通过。兼容层开启 28 项、关闭并启用 Fill 21 项、已安装 SDK 仓外测试执行器 1 项。另有 SDK 构建验证及[跨包独立消费](../../tests/check_installed_extensions.py)。
- 跨包验证包括缺规则头、重复路径、私有头隔离、实现集合漂移、移走 A 的源码后 B 从 SDK 编译、局部默认与显式选择、拒绝从宿主回退、拒绝不兼容覆装并逐文件核对前缀未变。最后把 CUDA 语言初始化调整到调用者目录作用域后，单独复跑了跨包验证和 CPU 单文件消费。
- [AddV2 类型记录](storage.jsonl) 中 12 个用例都实际执行。每种类型使用两个元素，整数覆盖最大值，包括 `2^64−1`。这是单组输入验证，未穷举实现的支持域。
- [仓外 CUDA RMSNorm](oot-exec.log) 的 4 个常规和 2 个空输入用例通过。外部实现与宿主实现同图，另检查地址重绑、原位执行、宿主默认不变。计时表仅使用宿主实现。

## 固定 Tensor SDK 的补充对照

[原始数据](a100-tensor.json)复用上述 4 轮 ABBA 和相同输入。基线是 `de67cba`
构建的 A100/Tensor SDK，候选是 `552c83a` 提交前同一工作区的正常构建，均使用
固定 ATen 依赖。编译和运行消费程序需要原 Torch 的 lib 目录，运行脚本增加
`--dependency-dir "$TORCH_LIB"`。两个进程各加载自己的 SDK 和同一个 RT。
独立消费者的 legacy 与 functional 检查运行 CPU Add，性能对照另行调用 GPU。

| FP32 项目 | 1 × 4096 | 128 × 4096 |
|---|---:|---:|
| AddV2 准备与销毁 | −0.165% | +0.187% |
| AddV2 即时调用 | −0.261% | +0.089% |
| AddV2 复用 Plan | −0.369% | −0.244% |
| RMSNorm 复用 Plan | +0.261% | −0.401% |
| 两个 Plan 连续调用 | −0.249% | −0.423% |
| 两算子同一张 Graph 重放 | −0.152% | −0.001% |

两版均有 5918 个已定义动态符号。有一处 `DispatchFunc` 模板实例的 ReLU 匿名命名空间
标识随编译单元变化。对 `cuobjdump -sass` 输出用
`sed -E "s/_[a-f0-9]{8}_[0-9]+/_TU/g"` 归一后，顺序和内容的 SHA-256 均为
`36ddb73375bc4cbe2e09a2a4db25f23f4e4685b33f99ba996712f8d78cf7a0b8`。
原始库及主机代码哈希不同。这里覆盖两个算子的热路径，不代表框架端到端时延。

## 干净提交的 Tensor SDK

`tools/build_base.py a100/tensor` 从干净的 `552c83a` 检出编译安装，核对 7 份输入库。
[构建回执](tensor-build.json)中的 `device_qualified` 仍为 false。安装后独立工程实际解析到新 Ops 和
原 RT，CPU Add 的共享正例 4 项和负例 2 项、legacy 与 functional 通过。
对这一份库和原 `de67cba` 制品执行了[同样的四轮 ABBA](a100-tensor-clean.json)。
候选的已定义动态符号数量、归一后的符号名集合和归一后的有序 SASS 均与上面的比较结果一致。

| FP32 项目 | 1 × 4096 | 128 × 4096 |
|---|---:|---:|
| AddV2 准备与销毁 | −0.272% | +0.074% |
| AddV2 即时调用 | −0.554% | −0.244% |
| AddV2 复用 Plan | +0.331% | −0.156% |
| RMSNorm 复用 Plan | −0.613% | +0.005% |
| 两个 Plan 连续调用 | +1.558% | −0.452% |
| 两算子同一张 Graph 重放 | −0.074% | −0.077% |

单行两个 Plan 连调的 8 对样本中有两对分别慢 26.65% 和 25.63%，其余 6 对在
−3.63% 到 +3.03% 之间。两臂分别取中位数为 8.007 和 8.869 微秒。
该项波动明显，不能从配对中位数推导每次调用都在 3% 以内。

按原约定只追加[一次复测](a100-tensor-repeat.json)。已核对设备 UUID、RT、
两份 SDK、消费程序指纹及顺序都没变。仍为 4 轮 ABBA。单行两算子连续提交的配对中位
变化为 +1.220%，两臂中位数为 8.064 和 8.077 微秒，单对范围为 −20.92% 至 +28.25%。
其余 11 项的配对中位变化均小于 +1.01%，其中两组图重放为 +0.408% 和 +0.212%。
两轮均未在配对中位口径观察到超过 3% 的差距，单行连续提交的波动仍在。
本次停止优化。没有用第二轮覆盖第一轮，也没有将结果外推到全模型、其他算子或其他设备。

## 型号选择与图寿命

[测试](target.cc)通过专用配方把仓外和内置实现聚合在同一 Registry。只在初始化时读取
真实设备的架构与 UUID。消费工程显式配置 90，包的安装属性仍为 80，A100 上只接受 80。
拒绝缺失镜像并检查显式指定优先。先发布仓外实现，再恢复默认，两个 Plan 及其各自捕获的图
同时存活。非默认流上交替重放共 20 次，逐次检查输出、输入与权重。程序不改应用默认配置。
本次 SDK SHA-256 为 `348f652f1318354fa08f8acfdaeb0ac25ad60a40f3946db1afe2a1305c081652`。
结果只验证 SM80 的这一组声明，其他设备的主机测试只检查筛选规则。

在源码根目录使用空闲设备，将 `RT`、`OUT` 设置为绝对路径，`OUT` 使用单独的新目录。

```sh
cmake -S . -B "$OUT/build" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DBUILD_TESTING=OFF -DCMAKE_PREFIX_PATH="$RT" \
  '-DINFINIOPS_PLATFORM_PACKAGES=nvidia/cuda/add_v2;nvidia/cuda/rms_norm' \
  "-DINFINIOPS_PACKAGE_PATHS=$PWD/examples/external_cuda;$PWD/verification/extension_ab/target-profile"
cmake --build "$OUT/build" -j3
cmake --install "$OUT/build" --prefix "$OUT/sdk"
cmake -S verification/extension_ab -B "$OUT/test" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=90 -DTEST_TARGET_SELECTION=ON "-DCMAKE_PREFIX_PATH=$OUT/sdk;$RT"
cmake --build "$OUT/test" --target check_target -j2
CUDA_VISIBLE_DEVICES="$GPU" LD_LIBRARY_PATH="$OUT/sdk/lib:$RT/lib:$LD_LIBRARY_PATH" "$OUT/test/check_target"
```

## 复跑

在独立目录中将 `old`、`new` 指向两份代码，`RT` 指向同一个 NVIDIA RT 安装目录，
`PROBE` 指向候选的 `verification/extension_ab` 绝对路径。下面使用原测试机的 CUDA 路径。
执行前确认 GPU 空闲，按机器调整编号、CPU 亲和性与工具链路径。

```sh
set -eu
export PATH=/usr/local/cuda-12.9/bin:$PATH
for m in old new; do
  cmake -S "$m" -B "build-$m" -G Ninja -DCMAKE_PREFIX_PATH="$RT" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=80 -DBUILD_TESTING=OFF \
    '-DINFINIOPS_PLATFORM_PACKAGES=nvidia/cuda/add_v2;nvidia/cuda/rms_norm'
  cmake --build "build-$m" -j3
  cmake --install "build-$m" --prefix "$PWD/sdk-$m"
  cmake -S "$PROBE" -B "probe-$m" -G Ninja -DCMAKE_BUILD_TYPE=Release \
    "-DCMAKE_PREFIX_PATH=$PWD/sdk-$m;$RT"
  cmake --build "probe-$m" -j3
done
taskset -c 18 python3 "$PROBE/compare.py" 1 "$RT" result.json
CUDA_VISIBLE_DEVICES=1 probe-new/check_storage --device nvidia --provider nvidia.cuda.add_v2
```

混合图复验使用 [examples/external_cuda/consumer](../../examples/external_cuda/consumer)，
配置相同的 SDK、RT 和 CUDA 架构。测试不修改原 SDK 或运行中的框架。
