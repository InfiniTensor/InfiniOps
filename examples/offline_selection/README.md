# 从安装后的 SDK 比较多种实现

这是开发用的离线样例。它有自己的一份 [默认配方](profile/package.json)，通过正常的包发现机制装入原生、Triton 和九齿实现。启用此样例需要显式选择这些包。默认目标 selection 调用类型化接口。可选目标 legacy_selection 使用旧接口。旧接口的独立接入范围见 [Legacy 调优说明](../../docs/LEGACY-TUNING.md)。

## 复现

使用与 InfiniRT 一致的 C++ ABI。实测为 Linux、Python 3.12、CUDA 12.9、SM80、ABI 1。先通过所在集群的准入流程选定空闲设备并设置 `CUDA_VISIBLE_DEVICES`，只暴露一张卡。九齿 0.26.0 生成器在构建时查询当前设备，已有 Triton 样例只生成 SM80 镜像。以下命令从源码根目录执行。将 RT 指向已安装的 NVIDIA InfiniRT，将 PY 指向已安装 ninetoothed 0.26.0、triton 3.4.0 及其构建依赖的 Python。运行期无需 Python DSL 编译器。

```bash
set -euo pipefail
src="$PWD"
sdk="$PWD/sdk-selection"
cmake -S . -B build-selection -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$RT" -DCMAKE_INSTALL_PREFIX="$sdk" -DCMAKE_INSTALL_LIBDIR=lib \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DBUILD_TESTING=OFF -DINFINIOPS_ENABLE_LEGACY=ON \
  '-DINFINIOPS_PLATFORM_PACKAGES=nvidia/cuda/rms_norm;nvidia/cuda/fused_add_rms_norm;nvidia/cuda/recurrent_gated_delta_rule;nvidia/cuda/add_v2' \
  "-DINFINIOPS_PACKAGE_PATHS=$src/examples/external_triton_rms;$src/examples/external_ninetoothed_rms;$src/examples/offline_selection/profile" \
  -DTRITON_AOT_PYTHON="$PY" -DNINE_AOT_PYTHON="$PY" -DNINE_AOT_RESIDUAL=ON '-DNINE_AOT_WIDTHS=1024;4096'
cmake --build build-selection -j6
cmake --install build-selection
cmake -S examples/offline_selection -B bench-selection -G Ninja \
  -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$sdk;$RT"
cmake --build bench-selection -j4
export LD_LIBRARY_PATH="$sdk/lib:$RT/lib:${LD_LIBRARY_PATH:-}"
python3 -ISB examples/offline_selection/run.py bench-selection/selection \
  "$sdk/lib/libinfiniops.so" | tee matrix.log
python3 -ISB examples/offline_selection/summary.py matrix.log
```

## 如何读结果

- [run.py](run.py) 固定本轮 FP32 输入、候选数量与窗口长度，逐项启动独立的 audit 和 bench 进程。它核对动态依赖路径，并把 Ops、RT、消费程序三个哈希纳入作用域。每个进程还报告 CUDA 设备 UUID、驱动与运行时 API 版本、计算能力。只在当前进程发布临时决定。
- [experiment.h](experiment.h) 枚举已注册实现，过滤不支持的输入、工作区和图能力。每次准备包括构建和析构，保留 Plan 只计调用，热图只计重放。各路径预热 32 次并复原数据。调用在一个非阻塞流内连续入队，窗口末同步，单位为微秒每次。数值对照在窗口外执行。这个协议衡量单流稳态吞吐，不能代表逐次阻塞延迟或首次编译、捕获成本。
- 每一行数据都是 A、B、B、A 四个完整窗口。`search` 比较默认与显式候选。`confirm` 比较默认与自动选择，独立复测五轮，每轮时间比均小于 0.97 才选用。未通过则保留默认。`same` 比较相同胜者的直接准备和自动准备，默认胜出时比较默认与空选择表。输出按行给出契约、形状、执行方式、最终实现、基准与自动耗时中位数、逐轮耗时变化中位数、同实现额外耗时比例中位数。
- 数值要求为 `abs(error) <= 2e-6 + 2e-5 * abs(reference)`。这是本样例的 FP32 参考检查。读取源张量和哨兵另做检查。RMSNorm 的参考使用双精度累计。九齿的权重只广播行，非均匀列权重可检出错误广播。宽度没有对应镜像时不参加竞争。
- [融合样例](profile/providers/composed.cc) 限定带权、连续 FP32。子计划按当前默认配方准备，先检查工作区和两个子绑定，再执行 AddV2、RMSNorm 和残差回写。外部预留的同流工作区大小等于输入字节数。原生、分解与九齿路径都连续检查四步双输出。额外的秩一用例验证显式分解，以及工作区少一字节时拒绝且不写入。
- [循环状态样例](state.h) 使用单 token、一个键头和两个值头，逐步核对完整状态池和输出，修改值及设备端槽位，覆盖倒序、负索引和上界越界。原生实现未声明可捕获时测试明确拒绝。可捕获的候选独立实测图重放，不计算无基准的加速比。

扩展新实现时使用原 Provider SDK，添加构建包并选择测试配方。更新样例的 [实现清单](expected.json) 和每个输入的预期数量，防止遗漏实现仍报告通过。新增语义则提供相应的参考、复位及验证，不修改通用搜索算法。此处的 CUDA 资源、镜像和输入均限于平台样例，单流测得的决定不能外推到其他上下文、精度、并发或模型。

## 在另一张卡上复用测量经验

在另一张同类设备上使用相同 SDK 和测量程序，仍只暴露一张卡。只导入本地受信任的完整日志。

```bash
python3 -ISB examples/offline_selection/run.py bench-selection/selection \
  "$sdk/lib/libinfiniops.so" --reuse-from matrix.log | tee replay.log
python3 -ISB examples/offline_selection/summary.py replay.log
```

[离线建议模块](../../tools/tuning/reuse.h) 只记录已经过本机复测的候选 ID。建议键包含部署、运行库、架构、平台提供的型号组、设备类型、进程内逻辑序号、特征、执行生命周期、计时窗口、工作区和完整契约键。只有建议键忽略物理 ID 和上下文代次。实际选择表仍使用当前设备与上下文身份，计划、内存、流和图均不跨设备共享。

目标设备先做完整数值验证。若建议仍属于合法候选，则仅将它与本地默认实现做 ABBA 搜索和五次新确认。未胜出保留默认。没有建议的输入重新完整搜索。显式请求复用却零命中时，命令返回失败。完整日志有长度上限、结束标记和摘要，用于识别损坏或截断，不提供来源认证。

这种方式能减少搜索次数，但可能遗漏新设备上更快的第三个实现。去掉 --reuse-from 可以独立重新全搜。离线建议不扩大 Legacy 产品配方。运行时只持有目标设备上重新选出的计划。

## 九齿可选包

普通 RMSNorm 和原位残差归一化共用生成器和参数布局。只需要普通 RMSNorm 时，不启用 NINE_AOT_RESIDUAL。构建时显式给出一个数字 CUDA 架构，要求构建卡与之相符。宽度、架构、开关或解释器路径改变会重新生成。运行前按实际主上下文、计算能力、权重与步长过滤。该样例只覆盖 FP32 的二维带权矩阵。其他数据类型、硬件后端及产品资格需单独验证。

## Legacy 安装后验证

在[旧接口产品配方](../../docs/LEGACY-TUNING.md)上启用调优，并追加以下参数。不要引入上方类型化演示专用的 profile。这里的 sdk 指向安装后的 Legacy 产品，ABI 要和它保持一致。

```bash
"-DINFINIOPS_PACKAGE_PATHS=$PWD/examples/external_ninetoothed_rms;$PWD/examples/external_triton_rms" \
-DTRITON_AOT_PYTHON="$PY" -DNINE_AOT_PYTHON="$PY" -DNINE_AOT_RESIDUAL=ON '-DNINE_AOT_WIDTHS=1024;4096'
```

```bash
cmake -S examples/offline_selection -B legacy-bench -G Ninja \
  -DBUILD_LEGACY_SELECTION=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=0 "-DCMAKE_PREFIX_PATH=$sdk;$RT"
cmake --build legacy-bench --target legacy_selection -j4
export LD_LIBRARY_PATH="$sdk/lib:$RT/lib:${LD_LIBRARY_PATH:-}"
probe=examples/offline_selection/run_legacy.py
exe=legacy-bench/legacy_selection
python3 -B "$probe" "$exe" fused result-fused external.nvidia.fused_add_rms_norm.ninetoothed_aot
python3 -B "$probe" "$exe" state result-state external.nvidia.recurrent_gated_delta_rule.triton_aot
python3 -B "$probe" "$exe" indexed result-indexed
```

每个结果目录必须是新目录。脚本在不同进程验证默认、显式槽位、临时表和最终胜者。计时关闭诊断。五组 ABBA 的首组搜索，后四组确认。Call 单独判定。若旧对象允许捕获，Make 按保留对象和图回放中较差的一项判定。没有合格候选时 decisions.json 为空，不生成发布表。indexed 检查旧语义排除，不产生候选。
