# Optional CUDA training RMSNorm

This source package exposes just the BF16 training pair from the existing
[GPU normalization library](../../../common/aten/operators/gpu/norms.inl).
The full common/aten/operators build can already run these contracts. This
package gives a CUDA-only build the same row kernels without a dependency
on LibTorch, Python, a framework allocator, or an inference provider.

| Explicit variant | Contract | Results |
| --- | --- | --- |
| nvidia.cuda.rms_norm_with_stats | infini.rms_norm_with_stats@1:Tensor.out | BF16 y and FP32 inverse RMS r |
| nvidia.cuda.rms_norm_backward | infini.rms_norm_backward@1:Tensor.out | BF16 dx and optional BF16 dw |

The library receives the actual saved r on backward. STD rounds the normalized
activation and the incoming weighted gradient to BF16 at the prescribed
boundaries. OFFSET adds one to the FP32 weight before scaling. Both use FP32
reductions. The two plans register as variants, with no default or online
selection change. The inference-only FlashInfer RMSNorm has a different ID,
signature and rounding boundary. It does not produce r.

The implementation instantiates the existing GPU header privately, including
its existing column-reduction template for widths that require a smaller
column divisor. The normal ATen build supplies a c10 stream accessor to this
header. The standalone package scopes that accessor to the live SDK stream
and restores it at return. The package lock includes all four GPU input
headers, the stream guard, the package recipe and the adapter. Use the
generated providers.sha256 to pin the reviewed package on rebuild.

## Use

For a Linux NVIDIA InfiniRT installation at RT, configure from the Ops root.
Use a fresh installation prefix.

```sh
cmake -S . -B build-rms -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$RT" -DCMAKE_INSTALL_PREFIX="$PWD/sdk-rms" \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DINFINIOPS_ENABLE_BUILTIN_CPU=OFF \
  -DINFINIOPS_ENABLE_LEGACY=OFF -DBUILD_TESTING=OFF \
  -DINFINIOPS_PLATFORM_PACKAGES=nvidia/cuda/rms_norm_with_stats
cmake --build build-rms -j2
cmake --install build-rms
```

Pass the explicit variant ID in Policy to the typed Registry. Check
can_prepare before selecting a plan. Use an explicit stream of the current
CUDA context and preserve storage until that stream completes. The provider
accepts positive [L,C] BF16 input with unit inner stride and row pitch at
least C, dense auxiliary tensors, C up to 5120, L up to 65535 × 256 and
L × pitch within signed 32-bit indexing. The contract checks data types,
epsilon, modes, injectivity and disjoint writes. A tall backward with dw
requires ceil(L/256) × C FP32 workspace elements when L exceeds 1024.
Supply independent aligned scratch according to plan.workspace_size_in_bytes().
When reusing a plan, order the streams before moving to the next one.
A false run_if_supported permits caller-side fallback before submission.
Propagate any launch exception without retrying. No production autograd
route or model binding is installed by this package.

## Installed SDK tests

```sh
p=providers/nvidia/cuda/rms_norm_with_stats/tests
cmake -S "$p" -B test-rms -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/sdk-rms;$RT"
cmake --build test-rms -j2
test-rms/shared_training --device nvidia --check-contracts
# Expose one idle NVIDIA device for the following tests.
for id in rms_norm_with_stats rms_norm_backward; do
  test-rms/shared_training --device nvidia --native-only --require-explicit-stream \
    --provider "nvidia.cuda.$id"
done
RMS_TEST_LIB="$PWD/test-rms/libtraining_test.so" python3 "$p/pair.py"
```

The test-only C interface accepts pointers from a Python CUDA fixture.
The fixture compares against PyTorch, exercises first-order autograd,
uses a deliberately different saved statistic, checks pre-submit rejection,
and counts successful calls and plan rebindings. It needs PyTorch with CUDA
and a driver supporting both the SDK and the installed PyTorch wheel.
