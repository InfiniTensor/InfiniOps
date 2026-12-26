# Standalone SDK benchmark for ATen CUDA FlashAttention

Use these IDs only in a standalone SDK. Do not include this package in a
plugin deployment. The plugin rejects physical ATen operations inside a
provider and aborts the process. Keep its device checks enabled.

This Linux C++20 package implements the existing packed FlashAttnVarlenFunc v1
contract. It requires the pinned PyTorch 2.11.0+cu130 wheel (git
70d99e998b4955e0049d13a98d77ae1b14db1f45), its C++11 ABI, and a compatible
CUDA driver. The package checks SHA-256 for the wheel libraries and relevant
headers. Check loader paths too, particularly when CUDA 12 and 13 runtimes
are both present. No Python extension or plugin is needed for execution.

Append `nvidia/torch_cuda/flash_attention` to the selected platform packages,
retaining the original primary for this contract. Set
`INFINIOPS_ATEN_FLASH_TORCH_ROOT` to the absolute wheel's torch directory.
For example, in a native NVIDIA SDK build with the usual RT revision and
hash pins and legacy disabled, a minimal selection is

```sh
cmake -S InfiniOps -B build \
  '-DINFINIOPS_PLATFORM_PACKAGES=nvidia/cuda/ops/attention/flash_attn_varlen_func/native.cu;nvidia/torch_cuda/flash_attention' \
  -DINFINIOPS_ATEN_FLASH_TORCH_ROOT="$T"
cmake --build build -j2
cmake --install build
```

* `nvidia.torch_cuda.flash_attn_varlen_func` calls
  `aten::_flash_attention_forward` on packed tensors with device prefixes.
  It can return FP32 LSE. Select this ID explicitly with a separately
  qualified VJP. Forward coverage alone must not opt a deployment into
  an unrelated backward implementation.
* `nvidia.torch_cuda.flash_attn_dense` calls
  `aten::_scaled_dot_product_flash_attention` through zero-copy BHSD views.
  Only one full equal-length sequence without LSE qualifies. Use an explicit
  provider ID. Record the installed library digest alongside the source lock.

The two ATen algorithms can differ in rounding and nonfinite propagation.
For example, a negative infinity in Q can produce a NaN row only in one
algorithm. Request the packed ID explicitly for packed behavior. No device-value scan, host synchronization, or
post-launch retry is used to select a provider. A saved-LSE request always
excludes dense. Backward is a separate contract and requires a separately
qualified provider. Do not assume that adding this package accelerates VJP.

Qualified inputs are SM80 BF16 MHA with contiguous THD storage, D divisible
by 8 up to 128, 16-byte aligned data, aligned contiguous int32 prefixes and
optional FP32 LSE. The public prefix value preconditions apply. No ALiBi,
paging, or local windows. Only the primary CUDA context with a normal
noncapturing stream or nullptr is supported. Current addresses are borrowed
only for submission. The caller keeps storage alive through stream completion.
ATen allocates output and LSE internally and copies requested results on
the guarded stream. Zero external workspace does not mean zero temporaries.

Run the shared attention suite first with the original primary. Then use
`--provider` and `--case` to test each aligned variant independently.
The BF16 positive for both IDs is `causal_bf16_head_128`. For additional
on-device checks set SDK, RT, CUDA_HOME, T and the corresponding runtime
library paths, expose one SM80 device and run `bash tests/build.sh` from
this directory, followed by `./check_flash_attention`.
