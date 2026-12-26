# Hygon ATen LayerNorm training forward

This optional provider implements `infini.layer_norm_training@1:LastAxis.OptionalAffine.out`.
It registers a variant with ID `hygon.aten.layer_norm_training:` followed by the
contract hash. Keep `hygon/dtk/layer_norm_training` for the default and backward.
To request this variant explicitly, pass the following policy to
`sdk::global_registry().prepare<contracts::LayerNormTraining>`.

```cpp
Policy{std::string("hygon.aten.layer_norm_training:") + contracts::LayerNormTraining::hash}
```

## Source and scope

The installed Hygon wheel reports Torch 2.9.0+das.opt1.dtk2604,
git_version `4e3c1e79303a0774d61d4d7efa36c8f27dac7dc6`, HIP 6.3.26093,
C++11 ABI 1. These identify the vendor build along with the SHA-256 manifest.
The dispatch declaration is in `ATen/ops/native_layer_norm_cuda_dispatch.h`,
and `libtorch_hip.so` exports `at::cuda::native_layer_norm`. No vendor source or
binary is bundled. The native CUDA device type in this wheel denotes HIP.

Inputs and optional affine terms are converted to FP32 on the caller's stream
before the library call. This avoids low-precision saved statistics. The
three results are copied into caller storage, converting only the output to
its contract dtype. Temporary allocations use Torch's allocator. This path
does not support graph capture or promise bitwise equality with DTK's ordered
reductions. Use the v1 contiguous, disjoint layouts, an explicit stream on
the current Hygon device, at most INT_MAX elements and a last dimension up to
65535. Wider rows can use the original through `prepare_preferred`. Pinned
requests reject unsupported bindings. Errors after submission propagate.

## Build and check

From the InfiniOps root, use a DTK 26.04 shell with an installed Hygon
InfiniRT SDK. Set RT to its prefix and REV to its source revision. The
tested SDK revision was `f4265df07c22b0b6b4b17f585df41980a6a74912`.
Use a fresh build directory and install prefix.

```bash
P=providers/hygon/dtk/aten_layer_norm_training
D=/opt/dtk/cuda/cuda
T=/usr/local/lib/python3.11/site-packages/torch
export LD_LIBRARY_PATH="$PWD/sdk/lib:$T/lib:$RT/lib:$D/lib64:/opt/dtk/lib:${LD_LIBRARY_PATH:-}"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
  -DCMAKE_INSTALL_PREFIX="$PWD/sdk" -DCMAKE_INSTALL_LIBDIR=lib \
  -DInfiniRT_DIR="$RT/lib/cmake/InfiniRT" -DINFINIOPS_PINNED_RT_REVISION="$REV" \
  -DINFINIOPS_PINNED_RT_SHA256="$(sha256sum "$RT/lib/libinfinirt.so" | cut -d' ' -f1)" \
  -DCMAKE_CXX_COMPILER="$D/bin/nvcc" -DCUDAToolkit_ROOT="$D" -DHYGON_DTK_CUDA_ROOT="$D" \
  -DINFINIOPS_HYGON_ARCH=gfx936 -DCMAKE_SHARED_LINKER_FLAGS=-Wl,--as-needed \
  -DINFINIOPS_ENABLE_BUILTIN_CPU=OFF -DINFINIOPS_ENABLE_LEGACY=OFF -DINFINIOPS_ENABLE_PORTABLE=OFF \
  -DHYGON_LINKED_TORCH_ROOT="$T" -DHYGON_LINKED_TORCH_PYTHON=/usr/local/bin/python3 \
  -DHYGON_LINKED_DEPENDENCY_LOCK="$PWD/$P/dtk-26.04.sha256" \
  -DHYGON_LINKED_HIP_INCLUDE_DIR=/opt/dtk/hip/include \
  -DINFINIOPS_PLATFORM_PACKAGES="hygon/dtk/layer_norm_training;hygon/dtk/aten_layer_norm_training" \
  -DINFINIOPS_PUBLIC_CONTRACTS="normalization/layer_norm_training;normalization/layer_norm_backward"
cmake --build build --parallel 2
cmake --install build
"$D/bin/nvcc" -x cu -arch=gfx936 -std=c++17 -O2 -DNDEBUG -D_GLIBCXX_USE_CXX11_ABI=1 \
  -DINFINIOPS_REQUIRE_ABI_CONFIG=1 -I"$D/include" -Isdk/include -I"$RT/include" -I. \
  -c "$P/tests/check.cc" -o build/check.o
"$D/bin/nvcc" -arch=gfx936 build/check.o -Lsdk/lib -L"$RT/lib" -L"$D/lib64" \
  -linfiniops -linfinirt -lcudart -L/opt/dtk/lib -lamdhip64 -o build/check
ldd -r build/check
# Run after reserving and exposing one idle device.
build/check test
build/check bench
```

Verify that the runtime loader resolves the same Torch installation as the
build. The test checks both providers against a double-precision CPU oracle.
The benchmark alternates 30 pairs after six warmup pairs and reports wall
microseconds per retained plan run including stream synchronization.
