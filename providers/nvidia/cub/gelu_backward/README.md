# NVIDIA CUB GeluBackward

Opt-in variant for `infini.gelu_backward@1:Tensor.Tensor.out`. Enable both
`nvidia/cuda/gelu_backward` and `nvidia/cub/gelu_backward`. The existing CUDA
provider remains the default. Request `nvidia.cub.gelu_backward` explicitly
through Policy. Test eligibility with can_prepare or run_if_supported before
using a different plan. Submission errors propagate without retry.

## Source and numerical boundary

The two-input traversal and single output store use NVIDIA CCCL 2.8.2
[`cub::DeviceTransform::Transform`](https://github.com/NVIDIA/cccl/blob/v2.8.2/cub/cub/device/device_transform.cuh)
from CUDA Toolkit 12.9.86. CMake pins the installed version, public entry
point, dispatch and tuning headers. No third-party headers are vendored.
The scalar functor follows the FP32 expression order and finite saturation
branch of [the existing dev CUDA provider](../../../common/cuda_style/gelu/backward.cuh).
The tanh/erf choice is specialized before submission. For BF16, each CUB
item covers four elements when all three addresses are 8-byte aligned
and the element count is divisible by four. Each execution checks the
rebound addresses. Other cases use scalar CUB items for the entire tensor.
Both paths use the same derivative and one transform. No intermediate tensor,
host readback, Torch dependency or PrivateUse1 dispatch is involved.

ATen CUDA 2.11.0+cu130 (70d99e998b4955e0049d13a98d77ae1b14db1f45)
gelu_backward.grad_input with approximate=tanh, unit gradient and finite
FP32 or BF16 input [-1e20, 1e20] returns [NaN, NaN] on A100. The suite
requires [0, 1]. The mode name alone cannot establish interchangeability.

Contiguous FP32, FP16 or BF16, equal shapes, up to INT32_MAX elements.
The two reads may coincide. The contract requires disjoint output. Recheck
the active device and stream context on each invocation. The caller owns
storage and orders successive stream bindings. The device test checks a
warmed single-kernel capture and replay on A100. The provider makes no
general graph guarantee.

## Reproduction

From the Ops source root, use the NVIDIA RT installation prefix RT, its
revision RT_REV and library digest RT_SHA, and the matching CUDA_HOME.
Run tests on one isolated GPU.

```sh
export SDK="$PWD/gelu-sdk"
cmake -S . -B gelu-build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DCUDAToolkit_ROOT="$CUDA_HOME" \
  -DCMAKE_INSTALL_PREFIX="$SDK" -DCMAKE_INSTALL_LIBDIR=lib \
  -DInfiniRT_DIR="$RT/lib/cmake/InfiniRT" \
  -DINFINIOPS_PINNED_RT_REVISION="$RT_REV" -DINFINIOPS_PINNED_RT_SHA256="$RT_SHA" \
  -DINFINIOPS_ENABLE_BUILTIN_CPU=OFF -DINFINIOPS_ENABLE_LEGACY=OFF \
  -DINFINIOPS_ENABLE_LM_COMPAT=OFF -DBUILD_TESTING=ON \
  '-DINFINIOPS_PLATFORM_PACKAGES=nvidia/cuda/gelu_backward;nvidia/cub/gelu_backward' \
  -DINFINIOPS_REQUIRED_TEST_SUITES=nvidia=activation/gelu_backward
cmake --build gelu-build --target infiniops_shared_suites -j2
cmake --install gelu-build
export LD_LIBRARY_PATH="$RT/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
gelu-build/infiniops_shared_suites --device nvidia --require-explicit-stream
RT="$RT" CUDA_HOME="$CUDA_HOME" bash providers/nvidia/cub/gelu_backward/tests/build.sh
LD_LIBRARY_PATH="$SDK/lib:$LD_LIBRARY_PATH" ./check_gelu_backward
```

## Optional online comparison

Build with `-DINFINIOPS_NVIDIA_CUB_GELU_BACKWARD_ONLINE=ON` to let immediate
BF16 calls compare this variant with the matching CUDA primary. The
default build keeps explicit selection. This group uses the same
`Registry::add_challenger` and `sdk::online::dispatch` path as a
`CANDIDATE` leaf. Prepared plans and pinned IDs retain their policy.
Set `INFINIOPS_ONLINE=0` before process startup to disable sampling.
Record the build option with the installed binary digest. Verify both
modes on the target runtime before deployment.
