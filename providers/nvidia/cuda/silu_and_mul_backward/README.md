# NVIDIA packed SiLU backward

Select `nvidia/cuda/silu_and_mul_backward` with `INFINIOPS_PLATFORM_PACKAGES`.
It adds `nvidia.cuda.silu_and_mul_backward` for the existing
`infini.silu_and_mul_backward@1:PackedTensor.out` contract. The package
supplies the first NVIDIA implementation when explicitly included. It sets
no product policy and has no dependency on a particular forward provider.

The NVIDIA stack checked for this package had ATen 2.11.0+cu130
(70d99e998b4955e0049d13a98d77ae1b14db1f45) with unary SiLU backward and
FlashInfer 0.6.12 (d768c14e7cf5dd5df45a8a1de78ae815879f108a) with fused
forward only. Neither provided the packed single-round backward entry.
The implementation follows the derivative in [CUDA SiLU backward](../silu_backward/silu_backward.cu)
and the aligned pack pattern in [gated activation](../gated_activation/gated_activation.cu).
A single CUDA submission writes both halves. FP16 and BF16 use FP32
intermediates throughout, FP64 uses double. The staged BF16 derivative
rounds intermediate products and cannot be substituted here.

Use an explicit stream belonging to the current device. The plan has zero
workspace, stores no pointers or stream and makes no graph capture promise.
Order prior submissions before moving a plan between streams. Dense tensors
of any positive rank and unit-column matrices including padded rows are
supported. Empty results perform no writes. The grid limits the half width
to 256 times INT_MAX. The common rule checks shapes, types and write overlap.
Read views may share storage. Odd widths or unaligned vectors use scalar
loads and stores, including after address rebinding. Other layouts and
missing streams fail preflight. A caller may use its original computation on
a preflight miss. Execution failures must propagate.

## Installed SDK check

Use an NVIDIA InfiniRT prefix in RT. From the InfiniOps root:

```sh
cmake -S . -B build-grad -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$RT" -DCMAKE_INSTALL_PREFIX="$PWD/sdk-grad" \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DBUILD_TESTING=OFF \
  -DINFINIOPS_ENABLE_BUILTIN_CPU=OFF -DINFINIOPS_ENABLE_LEGACY=OFF \
  -DINFINIOPS_ENABLE_LM_COMPAT=OFF \
  -DINFINIOPS_PLATFORM_PACKAGES=nvidia/cuda/silu_and_mul_backward
cmake --build build-grad -j2
cmake --install build-grad
cmake -S providers/nvidia/cuda/silu_and_mul_backward/tests -B check-grad \
  -DCMAKE_PREFIX_PATH="$PWD/sdk-grad;$RT"
cmake --build check-grad -j2
export LD_LIBRARY_PATH="$PWD/sdk-grad/lib:$RT/lib:$LD_LIBRARY_PATH"
check-grad/packed_suite --device nvidia --require-explicit-stream
check-grad/packed_check
```

Run with one authorized idle device visible. The shared suite checks both
the provider and functional routes. The independent consumer adds padded
rows, read aliases, write rejections, scalar and vector offsets and ordered
stream changes. The optional PACKED_TEST_BOOTSTRAP setting uses the SDK
test runner's shared-library entry in a supervised process.
