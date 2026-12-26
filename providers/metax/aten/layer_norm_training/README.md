# MetaX 原生 ATen LayerNorm 训练前向

显式选择 `metax.aten.layer_norm_training`。沿用
`normalization/layer_norm_training` v1，在同一 Registry 中通过
`add_variant` 与 `metax/maca/layer_norm_training` 共存，保留 MACA 默认项。
按 `Policy{"metax.aten.layer_norm_training"}` 准备，调用失败直接传给调用方。
需要回退时，只在准备阶段不支持或 `run_if_supported` 返回 false 时重新选择默认项。

## 依赖与来源

使用已安装的 MetaX PyTorch `2.8.0+metax3.5.3.9` Linux x86-64 原生发行包。
包内 `torch/version.py` 自报 git_version 为
`016d0a82133a58f06f34fa2b7aecbf29a9218a20`。此标识不单独证明厂商补丁版本。
配置时核对 ATen 算子、C10 流头与四个 Torch/C10 DSO 的 SHA-256，见
[provider-package.cmake](provider-package.cmake)。只链接使用者提供的库。
C500 验证环境为 MACA 3.5.3.18、mxcc 1.0.0、libstdc++ C++11 ABI 1，
另需匹配的 `libruntime_cu.so` 和 `libToolsExt_cu.so`。
保持单一原生 Torch 运行环境，禁止与同名的 CPU、NVIDIA 或其他版本 Torch DSO 混装在同一进程。
包内 compat 仅将该发行包 C10 头使用的运行时名称映射到 MACA 声明，不含算子实现。

mcDNN 1.1.1 的常规 Normalization API 只有按激活和按通道的模式。
本机 LayerNorm 图描述符可建图，但四种启发式均无候选，直接引擎 0
在实提交时返回 MCDNN_STATUS_BAD_PARAM。mcFlashInfer 的 RMSNorm 接口不输出统计。
因此直接调用此发行包的 `at::native::layer_norm_cuda`，不依赖 Python 或 PrivateUse1。

## 构建与验证

从 InfiniOps 仓库根目录运行。设置 RT 为 MetaX InfiniRT 安装前缀，
TORCH 为包含 include 和 lib 的原生 torch 目录，COMPAT 为上述两个兼容库所在目录。
在外部已隔离、获准使用的单卡环境下执行最后一行。

```sh
export MACA=/opt/maca
export LD_LIBRARY_PATH="$TORCH/lib:$COMPAT:$MACA/lib:$MACA/mxgpu_llvm/lib:$RT/lib:${LD_LIBRARY_PATH:-}"
cmake -S . -B build-ln -DCMAKE_CXX_COMPILER="$MACA/mxgpu_llvm/bin/mxcc" \
  -DCMAKE_PREFIX_PATH="$RT" -DInfiniRT_METAX_ROOT="$MACA" \
  -DINFINIOPS_METAX_ATEN_ROOT="$TORCH" -DCMAKE_BUILD_TYPE=Release \
  -DINFINIOPS_ENABLE_LEGACY=OFF -DINFINIOPS_ENABLE_BUILTIN_CPU=OFF -DBUILD_TESTING=OFF \
  -DINFINIOPS_PLATFORM_PACKAGES='metax/maca/layer_norm_training;metax/aten/layer_norm_training'
cmake --build build-ln -j2
export LD_LIBRARY_PATH="$PWD/build-ln:$LD_LIBRARY_PATH"
ldd -r build-ln/libinfiniops.so
"$MACA/mxgpu_llvm/bin/mxcc" -O2 -std=c++17 -Ibuild-ln/generated/include -Iinclude \
  -I"$RT/include" -I"$MACA/include" providers/metax/aten/layer_norm_training/tests/main.cc \
  -o build-ln/verify -Lbuild-ln -linfiniops -L"$RT/lib" -linfinirt -L"$MACA/lib" -lmcruntime
build-ln/verify
```

支持非空连续 rank 2/3、FP32/FP16/BF16、四种权重偏置组合，要求总元素数不超过
INT_MAX 和显式 primary context 流。地址和流可按 next Plan 协议重绑。
公共规则在执行前检查输出间及读写区间重叠。借用输入地址，在当前外部流上调用
原生 ATen，再将其分配的三个连续结果异步复制到调用者的输出，统计量为 FP32。
调用者负责输入输出寿命及跨流排序。无额外 SDK 工作区，不声明图捕获。
ATen 分配器开销及三次设备内复制均计入调用时间。
测试覆盖独立 FP64 参考、常数行、非整宽度、两条流、地址偏移、输入及边界保护、
别名拒绝和 BF16 4096×1152 的同步微基准。结果只衡量算子调用。

## 安装后共享套件

以下命令使用同一 SDK 与隔离设备，验证指定 provider 和共存配置。测试使用仓内
MetaX 设备夹具和原始共享数据。附加的顺序测试在显式流上安排依赖的拷入和读出，
依次切换 A/B/A，并验证修改 eps 后原计划无写入、默认计划重新准备并正确执行。

```sh
cmake --install build-ln --prefix "$PWD/sdk-ln"
export LD_LIBRARY_PATH="$PWD/sdk-ln/lib:$LD_LIBRARY_PATH"
cmake -S providers/metax/aten/layer_norm_training/tests -B check-ln \
  -DCMAKE_CXX_COMPILER="$MACA/mxgpu_llvm/bin/mxcc" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/sdk-ln;$RT" -DInfiniRT_METAX_ROOT="$MACA"
cmake --build check-ln -j2
ctest --test-dir check-ln -V
```

`check-ln/check_ln --trace` 只保留换流、回退及 BF16 实际形状，跳过计时。
使用 mcTracer 时核对应用输出的 PASS 及 trace 内的队列、内核和 D2D 字节数。
