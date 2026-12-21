# Moore Qwen3 QK normalization, rotary embedding and cache update

## Public source

The contract is the [Moore Threads vLLM-MUSA](https://github.com/MooreThreads/vllm-musa)
0.1.28 Python wrapper in `vllm_musa/jit_kernel/csrc/norm.py`, lines 226–268
(installed file SHA256
`4d466a339754d5e833517852e00bb16cf2b7ce498e33a1fb1ec21f4012cf9ff0`).
The Qwen3 consumer is `do_qwen3_qk_rope_and_kv_cache_update` in
`vllm_musa/v1/attention/backends/flash_attn.py`. The reference for padded
slots is `tests/jit_kernel/test_qk_mrope_negative_slots.py` in that distribution.

```python
def fused_qk_rmsnorm_mrope_cache_out(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    q_out: torch.Tensor,
    k_out: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    is_neox: bool,
    mrope_section_t: int,
    mrope_section_h: int,
    mrope_section_w: int,
    is_interleaved: bool,
    eps: float = 1e-6,
    gemma: bool = False,
) -> None: ...
```

## InfiniOps mapping

The public C++ type is `infini::ops::FusedQkRmsnormMropeCacheOut` in
`<infini/ops.h>`. The file stem and Python function keep the full upstream
name. As with other InfiniOps calls the eight input tensors precede the
attributes, with the four caller-allocated outputs last. Within each group
the upstream order is unchanged. C++ and generated Python require explicit
values for eps and gemma. No result tensor is allocated by the call.

```python
import infini.ops as ops

ops.fused_qk_rmsnorm_mrope_cache_out(
    q, k, v, q_weight, k_weight, positions, cos_sin_cache, slot_mapping,
    True, 64, 0, 0, False, 1e-6, False,
    q_out, k_out, key_cache, value_cache, stream=stream,
)
```

Moore slot 0 implements the text-only Qwen3 subset. It requires BF16
Q [T, H, 128], K and V [T, 1, 128], contiguous head weights [128] and
a contiguous [max_position, 128] table with cosine followed by sine.
Inputs may be views of a packed projection. The INT64 positions have
shape [3, T] and unit last stride. Sections (64, 0, 0) use the first
row exclusively, so a stride-zero expanded view is valid. The supported
attributes are NeoX rotation, noninterleaved sections, finite positive
epsilon and gemma=false. Other modes are rejected by dispatch.

Q and K results match their respective input shapes. The two contiguous
BF16 cache tensors have shape [capacity, 128] in flattened NHD order.
The caller supplies valid position indices and unique nonnegative slot
indices within capacity in a contiguous INT64 [T] vector. A negative
slot leaves both caches unchanged for that token. The kernel still writes
Q and K results for those tokens. All four results are written in one
launch. With independent outputs Q, K and V remain unchanged. Moore also
supports exact aliases q_out=q and k_out=k to reuse the projection buffer.
The caller must avoid other overlapping reads and writes.

The previous branch-local fused_qk_rms_norm_rope_cache interface is
retired. Rebuild bindings and consumers together. Replace its split
cosine and sine inputs with the original combined cache, expand the
positions, flatten paged caches and pass explicit Q/K outputs. The
InfiniLM attention backend uses views for all of these transformations
and checks provider support before submission. Other supported layouts
retain the separate normalization and cache-store path.

## Regression tests

Use the Moore profile `scripts/configs/ops_moore_qwen235.json` with
the installed Python bindings and run from the InfiniOps root.

```bash
python -m pytest -q tests/test_moore_fused_qk_rmsnorm_mrope_cache_out.py \
  tests/test_moore_silu_and_mul_per_block_quant.py \
  tests/test_moore_qwen3_decode.py tests/test_moore_w8a8_moe_decode.py
python -m pytest -q tests/test_ops_config.py tests/test_generate_wrappers.py \
  tests/test_resolve_linked_ops.py
```

The cache test checks bitwise equality to the two existing InfiniOps
operations, including the BF16 rounding point before rotation. For the
external vLLM-MUSA numerical comparison, use its test tolerance of
atol=0.02 and rtol=0.02 on float-converted outputs. The inference engine
and these regression tests do not require importing vLLM.
