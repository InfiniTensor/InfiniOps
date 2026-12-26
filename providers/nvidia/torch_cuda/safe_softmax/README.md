# ATen CUDA SafeSoftmax

这是 `infini.safe_softmax@1:Tensor.out` 的独立可选基准包。显式选择
`nvidia/torch_cuda/safe_softmax` 后注册 `nvidia.torch_cuda.safe_softmax`。
它用普通 Registry 记录，不声明 PRIMARY，不设置设备默认项。作为该设备
此契约的唯一提供者时由 Registry 推断默认项。组合多个实现时由产品指定
默认项，测试可通过 ID 定向选择。禁用本包无需 Torch。

## 来源与构建

直接使用 Linux x86-64 PyTorch 2.11.0+cu130 的 C++ 接口
[`at::_safe_softmax`](https://github.com/pytorch/pytorch/blob/70d99e998b4955e0049d13a98d77ae1b14db1f45/aten/src/ATen/native/transformers/attention.cpp)
和其已注册的 CUDA 运算。来源提交为
`70d99e998b4955e0049d13a98d77ae1b14db1f45`，使用安装包中的许可证。
未复制 PyTorch 代码或二进制。CMake 核对 wheel 的 version.py、关键头和
四个链接库的 SHA-256。保留 libtorch_cuda 的动态依赖以注册 CUDA 内核。
替换 wheel 需复核 ABI、校验值及数值。运行时应使用同一套库，配置时的
文件校验不能防止加载器选中另一份同名 DSO。

在 InfiniOps 源码根目录，指定已安装的 NVIDIA InfiniRT 前缀 RT、对应的
RT_REV 和 RT_SHA256、系统 CUDA_HOME，以及 wheel 中含 include、lib 和
version.py 的绝对目录 T。示例使用 GNU C++ 13、libstdc++ ABI 1、C++20
（仅本包）、CMake 3.31、CUDA Toolkit 12.9 和 A100。实测环境的 InfiniRT
依赖 libcudart.so.12，Torch 依赖 libcudart.so.13，链接器会发出冲突警告。
该组合使用支持 CUDA 13 的驱动兼容库 580.196.11。部署时复查加载路径和流测试。

```sh
export SDK="$PWD/sdk-aten"
export LD_LIBRARY_PATH="$SDK/lib:$RT/lib:$T/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
cmake -S . -B build-aten -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$SDK" -DCMAKE_INSTALL_LIBDIR=lib \
  -DCUDAToolkit_ROOT="$CUDA_HOME" -DInfiniRT_DIR="$RT/lib/cmake/InfiniRT" \
  -DINFINIOPS_PINNED_RT_REVISION="$RT_REV" -DINFINIOPS_PINNED_RT_SHA256="$RT_SHA256" \
  -DINFINIOPS_ENABLE_BUILTIN_CPU=OFF -DINFINIOPS_ENABLE_LEGACY=OFF \
  -DINFINIOPS_ENABLE_LM_COMPAT=OFF -DBUILD_TESTING=ON \
  -DINFINIOPS_PLATFORM_PACKAGES=nvidia/torch_cuda/safe_softmax \
  -DINFINIOPS_SAFE_SOFTMAX_TORCH_ROOT="$T" \
  -DINFINIOPS_REQUIRED_TEST_SUITES=nvidia=reduction/safe_softmax
cmake --build build-aten --target infiniops_shared_suites -j2
cmake --install build-aten
SDK="$SDK" RT="$RT" T="$T" CUDA_HOME="$CUDA_HOME" \
  bash providers/nvidia/torch_cuda/safe_softmax/tests/build.sh
# 在已获分配并限制为单卡的进程中执行
LD_LIBRARY_PATH="$PWD/build-aten:$LD_LIBRARY_PATH" build-aten/infiniops_shared_suites \
  --device nvidia --require-explicit-stream --provider nvidia.torch_cuda.safe_softmax
./check_safe_softmax
```

## 支持范围与生命周期

- FP32，秩 1 至 32，元素总数不超过 INT32_MAX。任意合法轴，包括负轴。
  契约校验地址跨度、自然对齐、输入和输出分离、非负步幅和输出无重叠。
  支持广播读取和带空隙的输出。空张量不写。非法绑定可在提交前拒绝。
- 调用方在当前 CUDA 设备的主上下文提供有效设备地址和同上下文的普通流，
  nullptr 表示默认流。拒绝特殊流哨兵和捕获，未声明图安全性。
  Plan 按实际执行绑定创建无所有权的 CUDA 视图，可按序换流、重绑地址。
  调用方保证底层存储存活至该流完成，并负责跨流依赖。
- 以 CUDAStreamGuard 设置并恢复 ATen 当前流。使用 InferenceMode，
  张量显式指定 CUDA，未接入 PrivateUse1。该接口只返回新张量，
  用同流 copy_ 写回外部输出。临时张量在 guard 作用域内分配、消费和析构，
  复用由 ATen 流感知分配器负责。InfiniOps 外部工作区为零，实际有额外
  显存和复制开销。底层异常直接传播，禁止写入后再切换实现。
