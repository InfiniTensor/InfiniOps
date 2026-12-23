"""Unit tests for the Gemma 4 MoE fused-dense GELU-tanh operator.

Verifies both the small-token decode fast path (tokens <= 16, vectorized BF16)
and the general prefill path (tokens > 16, aligned expert buckets) against a
per-expert PyTorch reference matching Gemma4TextExperts.
"""

import infini.ops
import pytest
import torch

from tests.utils import get_stream


if not hasattr(infini.ops, "moe_fused_dense_gelu"):
    pytest.skip(
        "`moe_fused_dense_gelu` is not available on this platform",
        allow_module_level=True,
    )


def _make_routing(topk_ids, num_experts, block_size, device):
    n, topk = topk_ids.shape
    pairs = n * topk
    capacity = pairs + num_experts * (block_size - 1)
    counts = torch.bincount(topk_ids.reshape(-1), minlength=num_experts)
    flat = topk_ids.reshape(-1)
    sorted_token_ids = torch.full((capacity,), pairs, dtype=torch.int32, device=device)
    expert_ids = torch.full(
        ((capacity + block_size - 1) // block_size,),
        num_experts,
        dtype=torch.int32,
        device=device,
    )
    offsets_i = 0
    block_cursor = 0
    for e in range(num_experts):
        cnt = int(counts[e])
        if cnt == 0:
            continue
        idxs = (flat == e).nonzero().reshape(-1)
        sorted_token_ids[offsets_i : offsets_i + cnt] = idxs.to(torch.int32)
        end_block = block_cursor + (cnt + block_size - 1) // block_size
        expert_ids[block_cursor:end_block] = e
        block_cursor = end_block
        offsets_i = end_block * block_size
    num_post = torch.tensor([offsets_i], dtype=torch.int32, device=device)
    return sorted_token_ids, expert_ids, num_post


def _reference_gelu(hidden, w13, w2, topk_weights, topk_ids):
    n, topk = topk_ids.shape
    out = torch.zeros_like(hidden, dtype=torch.float32)
    flat_ids = topk_ids.reshape(-1)
    flat_w = topk_weights.reshape(-1)
    m = w2.shape[2]
    for route in range(n * topk):
        e = int(flat_ids[route])
        token = route // topk
        gate_w, up_w = w13[e][:m].float(), w13[e][m:].float()
        hidden_f = hidden[token].float()
        gate = hidden_f @ gate_w.T
        up = hidden_f @ up_w.T
        activated = torch.nn.functional.gelu(gate, approximate="tanh") * up
        out[token] += flat_w[route] * (activated @ w2[e].float().T)
    return out


@pytest.mark.parametrize(
    "n, h, m, e, topk, block_size",
    (
        # Decode fast path (aligned BF16 vectorized dimensions matching Gemma 4 26B-A4B ratio)
        (1, 256, 64, 16, 8, 16),
        (8, 128, 32, 8, 4, 16),
        # Prefill path (per-expert BLAS GEMM buckets, tokens > 16)
        (20, 64, 32, 8, 4, 16),
    ),
)
@pytest.mark.parametrize(
    "dtype, rtol, atol",
    (
        (torch.bfloat16, 4e-2, 4e-2),
        (torch.float16, 2e-2, 2e-2),
    ),
)
def test_moe_fused_dense_gelu(n, h, m, e, topk, block_size, dtype, rtol, atol, device):
    if device != "cuda":
        pytest.skip("`moe_fused_dense_gelu` numeric test targets CUDA-like backends")
    torch.manual_seed(42)
    hidden = (torch.randn(n, h, dtype=dtype, device=device) * 0.2).contiguous()
    w13 = (torch.randn(e, 2 * m, h, dtype=dtype, device=device) * 0.2).contiguous()
    w2 = (torch.randn(e, h, m, dtype=dtype, device=device) * 0.2).contiguous()
    logits = torch.randn(n, e, device=device)
    topk_vals, topk_ids = torch.topk(logits, topk, dim=-1)
    topk_weights = torch.softmax(topk_vals, dim=-1, dtype=torch.float32).contiguous()
    topk_ids = topk_ids.to(torch.int32).contiguous()
    sorted_ids, expert_ids, num_post = _make_routing(topk_ids, e, block_size, device)
    out = torch.empty_like(hidden)

    infini.ops.moe_fused_dense_gelu(
        out,
        hidden,
        w13,
        w2,
        topk_weights,
        topk_ids,
        sorted_ids,
        expert_ids,
        num_post,
        block_size,
        stream=get_stream(device),
    )
    expected = _reference_gelu(hidden, w13, w2, topk_weights, topk_ids).to(dtype)
    torch.testing.assert_close(out, expected, rtol=rtol, atol=atol)
