# FlashInfer CUDA providers

Select `nvidia/flashinfer/generated` with an NVIDIA InfiniRT SDK and set
`INFINIOPS_FLASHINFER_INCLUDE` to the SDK directory containing
`flashinfer/{activation,norm,pos_enc,sampling}.cuh`. A FlashInfer wheel typically
places these under `flashinfer/data/include`. The build uses the C++/CUDA
headers directly. Loading the provider requires neither the Python wheel
nor the separately packaged FlashInfer sampling library.

`silu_and_mul` passes a device function to FlashInfer's activation kernel.
The function calls `cutlass::epilogue::thread::SiLu<float>`. The adapter
looks for `cutlass/epilogue/thread/activation.h` under the SDK include
directory first and then under `../cutlass/include` as packaged in the
wheel. A missing or incompatible scalar callback disables just this
mapping. There is no local activation formula or replacement kernel.

The adapter checks the target header declarations. Unrecognized or absent
entry points are recorded in the build's
`generated/providers/flashinfer/nvidia/manifest.json`. Set
`INFINIOPS_GENERATED_flashinfer_ONLY` to a semicolon-separated list of
contract paths to require a specific subset, or use
`INFINIOPS_GENERATED_flashinfer_EXCLUDE` to disable a known incompatible
mapping. Rerun CMake after changing SDKs. Compilation and direct execution
on the device are still required to qualify an SDK.

## SDK qualification

The reference build uses FlashInfer 0.6.7 headers with CUDA 12.9 and sm80.
The signature probe recognizes nine mappings in each of the upstream
0.5.2, 0.6.7 and 0.7.8 wheels using each wheel's own CUTLASS headers.
The manifest records `activation_launch` when activation is enabled.
The earlier kernels have a scalar tail. The 0.7.8 kernel requires an
explicit vector width. Its launcher chooses the largest power of two
dividing the row width, up to 16 bytes per vector.

Keep the wheel's `data/cccl` directory beside `data/include` when present.
In 0.7.8, RoPE pulls in `cuda::fast_mod_div` from this directory on CUDA
12.9. Older 0.5.2 reduction headers refer to `PackType` unconditionally,
so the generator enables the SDK's FP8 type declarations for this
translation unit. This does not add FP8 to the supported contract dtypes.

To probe a candidate SDK without loading a CUDA runtime, run this from the
repository root with an empty scratch directory for the generated files.

```sh
python3 -B tools/generate_providers.py --device nvidia \
  --adapter providers/nvidia/flashinfer/generated/provider_adapter.py \
  --contracts contracts --sdk "$FLASHINFER_INCLUDE" --output "$BUILD/fi-probe"
```

Compare the manifest's header hashes, generated mappings and skips with
your target SDK. The adapter records its own source hash separately.
The generated translation unit stays in the build tree.

## Supported inputs

All mappings require nonempty dense tensors, 16-byte aligned base pointers,
and flattened element counts fitting signed 32-bit indexing. Floating
operands use matching FP16, BF16 or FP32 storage unless restricted below.

| Contract | Additional restrictions |
| --- | --- |
| `activation/silu_and_mul` | The scalar-tail launcher requires an output row smaller than 16 bytes or divisible by 16 bytes. The explicit-width launcher accepts every nonempty width. |
| `reduction/softmax` | FP32, last axis, disjoint output. Small batches of up to 128 rows with width at least 24,576 need SDK scratch and are excluded. |
| `normalization/rms_norm` | Separate input and output, matching weight type. |
| `normalization/grouped_rms_norm` | Positive group size dividing the last dimension. Independent weight slices are indexed by the group. |
| `normalization/fused_qk_rms_norm` | FP16 or BF16. The combined row count must fit a signed 32-bit grid. |
| `normalization/layer_norm` | Separate input and output. Bias is optional. |
| `normalization/fused_add_rms_norm` | FP32 storage, weight present and scratch within the shared-memory budget. |
| `normalization/rms_norm_residual_fp32` | Matching storage and no post-residual. |
| `position/rotary_embedding` | Forward full NeoX heads of width 64, 128, 256 or 512, query and key present, FP32 cache. |

The fused residual contract normalizes the value **after** rounding it
into residual storage. FlashInfer normalizes the unrounded sum, so the
fused path is admitted only for FP32. RoPE and the fused residual mutate
inputs and do not enter an online timing race.

Three out-of-place normalization contracts share a joint row schedule.
This is a CUDA adapter kernel using FlashInfer warp reductions and
reciprocal square root primitives. It consumes independent row sets and
periodic scales. The grid includes every group or both Q and KV inputs in
a single launch. For `rms_norm_residual_fp32`, the FP32 sum feeds the
reduction before the sum and normalized result are rounded independently.
All outputs are disjoint. The joint schedule uses no caller scratch.

Use the ordinary native providers alongside this package for full contract
coverage. A standalone package covers only the domains above. Request
`nvidia.flashinfer.<operator>` explicitly to qualify that provider and
check its direct timings. The session cases in the shared suites exercise
all nine mappings, including signed affine parameters and a full-head RoPE
quarter turn. Unqualified inputs must remain visible in the reports.

See the [optional FlashInfer package](../../../../tools/flashinfer_pack/README.md)
for additional generated C++ contracts, a versioned Python API catalog
and isolated SDK comparison probes.
