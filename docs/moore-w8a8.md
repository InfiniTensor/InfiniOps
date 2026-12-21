# Moore W8A8 activation and routing

## Activation contract

The interface follows vLLM's Python wrapper at the installed source revision
`2cf0a6915ce544dc493a0990f2ea38d81601128a`,
`/vllm-workspace/third_party/vllm/vllm/_custom_ops.py` lines 439-488.
The consumer is `vllm/model_executor/layers/fused_moe/experts/triton_moe.py`.
The numeric reference is `csrc/libtorch_stable/quantization/fused_kernels/fused_silu_mul_block_quant.cu`
and the INT8 lower bound is in `csrc/quantization/utils.cuh` at that revision.
Execution uses InfiniOps and MUSA without loading vLLM.

```python
def silu_and_mul_per_block_quant(
    input: torch.Tensor,
    group_size: int,
    quant_dtype: torch.dtype,
    scale_ub: torch.Tensor | None = None,
    is_scale_transposed: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]: ...
```

The public InfiniOps stem and Python export are `silu_and_mul_per_block_quant`.
The C++ class is `SiluAndMulPerBlockQuant`. Following the repository's
tensor-first convention, the optional scale upper bound follows the input.
Pass the integer group size, output DataType and transpose flag explicitly.
Use an empty optional for the default bound and false for ordinary scales.
The final two tensors replace the two return values in order. The input is
read only. Provide separate writable buffers for packed data and scales.

```python
infini.ops.silu_and_mul_per_block_quant(
    input, None, group_size, torch.int8, False, output, scales, stream=stream
)
```

For contiguous BF16 input [rows, 2 * width], output is contiguous INT8
[rows, width]. FP32 scales have logical shape [rows, width / group_size].
When transposed, allocate a contiguous tensor with the reversed shape and
pass its transpose. The Moore provider requires 16-byte input and 8-byte
output alignment, nonempty input and exact group divisibility. It supports
INT8 with no scale upper bound. FP8 and FP16 input paths are unsupported.

For the reference groups 64 and 128, compute SiLU and multiply in FP32,
floor the absolute maximum divided by 127 at FP32 epsilon and round to nearest.
The 192-channel Moore extension for Qwen preserves the previous BF16
activation rounding and uses max(absmax, 1e-12) / 127. The reference
implementation only accepts 64 and 128. The 192-channel test compares
every code and scale against the two original InfiniOps calls.

## Device routing

The existing internal cumulative router returns 128 inclusive INT32 ends.
Moore MoeGroupedMatmul accepts these directly for group_list_type 0, contiguous
INT8 activations and weights, and FP32 row and channel scales. This decode
provider accepts up to 256 routes. Its generated Python test entry is
`infini.ops._deepseek_v4.moe_grouped_matmul`. The original exclusive scan
provider remains available for prefill, residual corrections and other shapes.

The Qwen profile is `scripts/configs/ops_moore_qwen235.json`. Run
`tests/test_moore_w8a8_moe_decode.py` and
`tests/test_moore_silu_and_mul_per_block_quant.py` on a Moore device after rebuilding
the native library and generated bindings.
