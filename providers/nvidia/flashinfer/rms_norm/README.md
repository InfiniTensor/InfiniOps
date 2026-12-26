# Optional FlashInfer RMSNorm

Select `nvidia/flashinfer/rms_norm` explicitly. It publishes only the variant
`nvidia.flashinfer.rms_norm` for `infini.rms_norm@1:Tensor.weight.eps.out`.
It never claims the NVIDIA default. In an assembly containing only this
variant, request it with `Policy{"nvidia.flashinfer.rms_norm"}`. Unpinned
calls need a separate default. A missing or unsupported pinned ID fails before
submission. A caller can use `can_prepare` to select another qualified plan
before submission. Do not catch a submitted failure and retry.

## Source and ABI

The public [FlashInfer header](https://github.com/flashinfer-ai/flashinfer/blob/d768c14e7cf5dd5df45a8a1de78ae815879f108a/include/flashinfer/norm.cuh)
comes from flashinfer-python 0.6.12 (Apache-2.0), wheel
`flashinfer_python-0.6.12-py3-none-any.whl`, SHA-256
`0c7a01e586b4796810d974cbf13a9c0eb2ade6a94d12e3220cf7782a1c09b8d3`.
The installed `_build_meta.py` identifies commit
`d768c14e7cf5dd5df45a8a1de78ae815879f108a`.
Set the site directory containing both `flashinfer/` and its dist-info.
CMake verifies the two metadata files and all 11 wheel headers observed
with CUDA 12.9.86 against `wheel.sha256`. Recheck the compiler dependency
list and the kernel ABI before changing wheel or toolkit. Keep the upstream
license and applicable notices with binary distributions.

The CUDA TU instantiates `flashinfer::norm::RMSNormKernel<Vec,T>` directly
using CUDA Runtime's typed extended launch with input, weight and output
pointers, three uint32 element counts (width and two row strides), float
weight bias zero and the plan's float epsilon. Each block is one row,
32 lanes per warp, up to eight warps and one shared float per warp.
No Python, TVM, Torch dispatcher, external JIT or FlashInfer DSO is needed.
The wheel's full precision reduction and scaling precede the final storage
conversion. A 16-byte vector launch is used only for compatible live
pointers, strides and width. Otherwise the same upstream kernel uses one
element per access.

## Domain and ownership

* Current NVIDIA device, matching FP16, BF16 or FP32 input, weight and output.
  The public v1 metadata, epsilon, last-axis, alias and padding rules apply.
  Width is at most 65536, total rows at most INT32_MAX, nonempty input and
  output storage spans at most UINT32_MAX elements. Empty batches or heads
  submit nothing. Irregular rank-three layouts launch per batch.
* Pass an explicit stream owned by the current CUDA context and independent, element-aligned device workspace
  of `plan.workspace_size_in_bytes()` bytes to `plan.run`, or supply a
  stream-ordered allocator to `plan.call`. For matching strides the plan
  reserves up to 256 KiB even for disjoint bindings, so addresses may later
  rebind to exact alias. The upstream kernel uses restricted pointers.
  Exact alias writes to scratch then copies only logical output bytes back
  on the same stream. Padded aliases use one row per copy.
* Keep all storage alive until completion and order streams when reusing a
  plan. The existing NVIDIA active-stream helper uses the driver API to
  validate context ownership on each call. The package makes no general graph-safety claim. The test inspects
  captured nodes on a non-default stream to verify the actual kernel.

## Build and check

From the InfiniOps root, use a fresh install prefix, an NVIDIA InfiniRT SDK
and the wheel site above. Tested with GCC 13.3, C++17, libstdc++ ABI 1,
CUDA 12.9.86 and SM80. The test consumer uses the repository's shared
matrix transport and the installed SDK's suite and oracle.

```sh
cmake -S . -B build-fi -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$RT" -DCMAKE_INSTALL_PREFIX="$PWD/sdk-fi" \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DINFINIOPS_ENABLE_BUILTIN_CPU=OFF \
  -DINFINIOPS_ENABLE_LEGACY=OFF -DINFINIOPS_ENABLE_PORTABLE=OFF \
  -DINFINIOPS_PLATFORM_PACKAGES=nvidia/flashinfer/rms_norm \
  -DINFINIOPS_FLASHINFER_RMS_SITE="$SITE" -DBUILD_TESTING=OFF
cmake --build build-fi -j2
cmake --install build-fi
cmake -S providers/nvidia/flashinfer/rms_norm/tests -B check-fi -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/sdk-fi;$RT"
cmake --build check-fi -j2
check-fi/shared_rms --device nvidia --check-contracts
# Run the device tests with one available GPU exposed.
check-fi/check_flash_rms
key=infini.rms_norm@1:Tensor.weight.eps.out
check-fi/shared_rms --device nvidia --require-explicit-stream \
  --provider nvidia.flashinfer.rms_norm --native-only \
  --case "$key/signed_weight_eps_quarter" --case "$key/three_dimensional_padded_rows" \
  --case "$key/zero_input_positive_eps" --case "$key/single_feature_eps_zero"
```

The shared FP64 storage case is outside the variant's domain. The typed
matrix also exercises the shared low-precision fixtures, address and stream
rebinding, exact alias, guards, pre-submit rejection and a rounding witness.
The CUDA event loop times repeated prepared calls with warm buffers. It is
a microbenchmark only.
