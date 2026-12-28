# Matrix layout providers

InfiniRT owns allocations, devices, streams, and the lifetimes of borrowed views.
InfiniOps describes mathematical layouts, checks operand compatibility and dispatches
the calculation. Every component uses an ordinary TensorView. Rebinding a view
cannot implement a data permutation or create a valid sparse index structure.
An opaque backend descriptor remains internal to its provider.

## Building an SDK-specific trial

Run the generator in the target Python environment. The generator probes the
loaded ATen SDK, checks the target allocation dispatch key, and writes only
candidates with the required registrations. A dense dispatch registration
alone does not qualify a sparse implementation.

```sh
python3 tools/aten_layout_pack/generate.py build/layout-package --device cpu --dispatch-key CPU --trial
```

Select `common/aten/operators` in generated ATen mode and include the resulting
directory in `INFINIOPS_PACKAGE_PATHS`. Use an empty output directory. Device
and Torch version must match the kit at configure time. The optional
`--standalone-pool` flag adds the existing logical `adaptive_avg_pool2d`
contract with a oneDNN implementation on a capable CPU SDK. Omit the flag
when a functional package already owns that contract. A missing oneDNN
backend is reported even when its schema is registered.

Use the ordinary tensor-case runner with named and default entries. For
accelerators require an explicit stream. Validate the complete run using
`tools/aten_pack/qualify.py`, including direct-call samples and library
fingerprint. A generated trial is not evidence of supported hardware,
successful execution or certified shapes. No Python callback is used at runtime.

## Layout conventions

All buffers below are caller-owned contiguous tensors. Writable components
must be mutually disjoint and disjoint from every input. Dtype and physical
shape are part of the contract. Sparse indices are int64. Sparse values and
matrix inputs share one FP32 or FP64 dtype. Empty component buffers are
excluded in this version. Sparse execution checks index contents with ATen
before using them. This can synchronize device work. Exact sparse output
component shapes must be supplied. All outputs are checked before any copy.
A device failure after a copy has started does not provide rollback.

| Contract | Physical input | Physical result |
|---|---|---|
| `sparse_hybrid_mm` | COO indices [2, nnz], values [nnz], logical rows, dense right matrix [K, N] | Hybrid COO indices [1, R] and values [R, N] |
| `sparse_addmm` | Base COO, left COO, logical rows, dense right matrix, alpha and beta | Raw ATen COO indices [2, P] and values [P], potentially uncoalesced |
| `sparse_sampled_addmm` | CSR row offsets [M+1], columns and values [nnz], dense left and right matrices, alpha and beta | CSR offsets, columns and values over the same stored positions |
| `pack_matrix_tiles` | Matrix [K, N], positive block sizes H and W dividing K and N | [N/W, K/H, H, W] |
| `matmul_tiled_rhs` | Matrix [M, K] and packed [N/W, K/H, H, W] | Matrix [M, N] |

For hybrid COO, R is the number of distinct stored rows after coalescing.
The SDK can return multiple entries for one row. Combine them before publication.
For sparse addmm the provider uses the same ATen composition on all devices.
It concatenates scaled base entries with the row products of hspmm, including
explicit zeros. The manifest records the target projection and decomposition.
An SDK may register sspaddmm while implementing only a throwing stub.
For sparse addmm, P counts stored contributions, including duplicates. The
caller must know the output structure. The two COO inputs use the same
logical row count. Their logical column counts are inferred from the right
operand. Reconstruction of an uncoalesced output requires summing duplicate
coordinates. For sampled addmm, explicit zeros in the input pattern count as
stored entries. Empty CSR rows are valid.

The element at [i, j] maps to [j/W, i/H, i%H, j%W] using integer division.
Packing copies directly into the destination through a view. The generic
matmul path restores the logical operand with a permutation and reshape,
which can allocate a full temporary weight, then executes ATen mm.out.
It supports FP16, BF16 and FP32 without padding. A format-specific fast
provider can consume the same physical representation without changing
the mathematical contract. InfiniRT must not reinterpret this buffer as
an ordinary row-major matrix.

The optional pooling provider converts contiguous FP32 NCHW values to
oneDNN, calls its adaptive average pooling implementation, and materializes
dense output. Windows must divide the spatial extents exactly. No opaque
handle, allocator ownership, descriptor compatibility or zero-copy
interoperability is promised across library versions.

## Generating on a separate machine

Capture the real target dispatch keys before offline generation.

```sh
python3 tools/aten_pack/probe.py nvidia target.json --layouts
python3 tools/aten_layout_pack/generate.py trial --device nvidia --dispatch-key CUDA --dispatch target.json --trial
```

The sparse dispatcher inventory is independent from dense registrations.
The generator requires matching signatures and a target-specific allocation key.
An older inventory without layout information produces only eligible dense
conversions and matrix operations. Probe private oneDNN capabilities locally.

For qualification, follow the [common build and runtime protocol](ATEN-FUNCTIONAL-PACK.md).
Call `verify_loaded` inside the Linux host after loading both images, collect
both timing paths and retain the entire transcript including the identity line.
