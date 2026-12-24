# Training correctness and provider recovery

This change set is based on `5b6b1503` and keeps the public contracts and
legacy adapters unchanged.

## Correctness repairs

- Cambricon Fill writes 64-bit scalar values as two 32-bit words on the
  device stream. The old direct 64-bit parameter path was truncated on MLU590.
  The 576-case mask reproduction is now 0/576, and the combined provider probe
  passed 23 integer, activation, and convolution cases.
- Hygon BF16 GEMM retains the TN and NN guarded paths, including wide
  dimensions and non-BLAS output packing. The device probe passed 448
  interleaved submissions across the four required columns, with a final
  112-submission recheck.
- Gated Delta plans now validate workspace presence, size, alignment,
  integer overflow, tensor span, and every rebound tensor before submission.
  The CPU binding test covers each of the 11 bindings and the Ascend device
  probe covers four invalid workspaces and repeated execution.
- MetaX Copy keeps its storage-alias checks. The independent reproducer
  confirms that the overlap is in MACA asynchronous allocation. The RT
  synchronous-allocation fallback avoids the overlap in the same reproducer.
  This repository does not silently change the vendor allocator.

## Capability and performance additions

The training profiles register integer multiplication on all five targets,
Ascend foreach quotient kernels, and MetaX triangular providers. NVIDIA,
MetaX, and Hygon use the shared CUDA-style integer and layout helpers.
Hygon Cat uses the batched row path. The NVIDIA sum path has a parallel
reduction for qualified layouts. LayerNormTraining uses a width-independent
FP32 Welford reduction for rows wide enough to use the selected backend
thread count, while narrow rows keep the original path.

The common GDR workspace checker and the provider-owned MetaX MCDNN handle
are private implementation components. No contract hash or legacy signature
was changed.

## Validation

The catalog, code generation, and legacy compatibility tests pass. The CPU
build reports 44/44 CTest tests passed, including `gated_delta_workspace`.
Fresh SDK builds completed for NVIDIA CUDA, MetaX MACA, and the Ascend
pointwise/foreach/GDR package subset. The NVIDIA probe passed LayerNorm,
integer multiplication, sum on both axes, and grouped/dilated convolution.
The MetaX probe passed LayerNorm, integer multiplication, CopyRows, and
workspace geometry. The Ascend probe passed integer multiplication, foreach
division, and GDR workspace rejection/replay.

The Cambricon eight-card Gemma run has matching first eight losses and is
still required to complete the requested 100-step acceptance before that
long-run gate can be marked complete.
