# Optional MetaX expert compute provider

`MoeFusedDense` consumes the existing alignment metadata with native MACA kernels. Decode
uses one matrix row per route. Prefill packs contiguous rows from each alignment block.
Both paths submit two `mcblasGemmBatchedEx` calls using pointer tables produced on the
caller's device stream. The kernels apply SwiGLU and reduce expert output in top-k order.
Optional biases enter the GEMM epilogues before rounding each projection to the operand dtype.

Add this directory to the MACA recipe's `INFINIOPS_PACKAGE_PATHS` along with the existing
MoE alignment package. Use the outer `mxcc` compiler, LM compatibility SDK and the matching
`METAX_LINKED_SDK_ROOT`. The provider uses FP16 or BF16 matrices and caller-owned aligned
workspace. Its per-thread handle belongs to the preparing primary context. Its `capture_safe`
value remains false pending Graph qualification.

The C500 comparison reuses the [shared expert fixture](../../suites/moe/moe_fused_dense.json)
and a larger prefill case derived from the same data. Use the
[shared MACA consumer](../../verification/metax_routed_ops) to reproduce the
[device results](../../verification/evidence/contract-progress-20261117/metax-moe-dense-source-package-20261122.json).
