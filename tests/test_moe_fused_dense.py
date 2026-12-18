"""Numeric tests for the MoE fused-dense operator.

Builds the packed-routing inputs the same way `moe_align_block_size`
produces them (sequential expert buckets, aligned to `block_size`),
then checks the fused gate/up/down projection against a per-expert
torch reference.
"""

import infini.ops
import pytest
import torch

from tests.utils import get_stream

if not hasattr(infini.ops, "moe_fused_dense"):
    pytest.skip(
        "`moe_fused_dense` is not available on this platform",
        allow_module_level=True,
    )


def _make_routing(topk_ids, num_experts, block_size, device):
    """Produce sorted_token_ids/expert_ids/num_tokens_post_pad matching
    the moe_align_block_size sequential-bucket layout."""
    n, topk = topk_ids.shape
    pairs = n * topk
    capacity = pairs + num_experts * (block_size - 1)
    counts = torch.bincount(topk_ids.reshape(-1), minlength=num_experts)
    sorted_token_ids = torch.full((capacity,), pairs, dtype=torch.int32, device=device)
    # Sequential buckets: expert e occupies rows [offset_e, offset_e + count_e).
    row = 0
    token_rows = []
    for e in range(num_experts):
        token_rows.append((e, counts[e].item()))
        row += counts[e].item()
        pad = (-row) % block_size
        row += pad
    flat = topk_ids.reshape(-1)
    row_cursor = 0
    for e in range(num_experts):
        cnt = counts[e].item()
        for i in range(cnt):
            pass
        row_cursor += cnt
        pad = (-row_cursor) % block_size
        row_cursor += pad
    # simpler: compute per-expert rows then scatter
    sorted_token_ids = torch.full((capacity,), pairs, dtype=torch.int32, device=device)
    expert_ids = torch.full(
        ((capacity + block_size - 1) // block_size,),
        num_experts,
        dtype=torch.int32,
        device=device,
    )
    offsets_i = 0
    for e in range(num_experts):
        cnt = int(counts[e])
        block_start = offsets_i
        for j in range(cnt):
            # find (j+1)-th token routed to expert e
            idx = (flat == e).nonzero()[j].item()
            sorted_token_ids[block_start + j] = idx
        offsets_i += cnt
        offsets_i = (offsets_i + block_size - 1) // block_size * block_size
    num_post = torch.tensor([offsets_i], dtype=torch.int32, device=device)
    n_blocks_used = offsets_i // block_size
    expert_ids[:n_blocks_used] = 0
    block_cursor = 0
    for e in range(num_experts):
        cnt = int(counts[e])
        if cnt == 0:
            continue
        start_block = block_cursor
        end_block = (block_cursor * block_size + cnt + block_size - 1) // block_size
        expert_ids[start_block:end_block] = e
        block_cursor = end_block
    return sorted_token_ids, expert_ids, num_post


def _reference(hidden, w13, w2, topk_weights, topk_ids, block_size):
    # Keep the oracle independent of the accelerator BLAS used by the operator.
    result_device = hidden.device
    hidden = hidden.cpu()
    w13, w2 = w13.cpu(), w2.cpu()
    topk_weights, topk_ids = topk_weights.cpu(), topk_ids.cpu()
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
        activated = torch.nn.functional.silu(hidden_f @ gate_w.T) * (hidden_f @ up_w.T)
        out[token] += flat_w[route] * (activated @ w2[e].float().T)
    return out.to(result_device)


@pytest.mark.parametrize(
    "dtype, rtol, atol",
    (
        # The fused-dense implementation computes through the reduced
        # (fp16/bf16) BLAS path; fp32 is rejected at Make time.
        (torch.float16, 2e-2, 2e-2),
        (torch.bfloat16, 4e-2, 4e-2),
    ),
)
def test_moe_fused_dense(dtype, rtol, atol, device):
    if device != "cuda":
        pytest.skip("`moe_fused_dense` numeric test targets the metax/cuda backend")
    torch.manual_seed(0)
    n, h, m, e, topk, block_size = 4, 8, 6, 3, 2, 4
    if torch.version.cuda:
        h, m = 16, 16
    hidden = torch.randn(n, h, dtype=dtype, device=device).contiguous()
    w13 = torch.randn(e, 2 * m, h, dtype=dtype, device=device).contiguous()
    w2 = torch.randn(e, h, m, dtype=dtype, device=device).contiguous()
    logits = torch.randn(n, e, device=device)
    topk_weights, topk_ids = torch.topk(torch.softmax(logits, -1), topk, dim=-1)
    topk_weights = topk_weights.contiguous()
    topk_ids = topk_ids.to(torch.int32).contiguous()

    sorted_ids, expert_ids, num_post = _make_routing(topk_ids, e, block_size, device)

    output = torch.empty(n, h, dtype=dtype, device=device)

    # Keep the explicit scratch buffer alive across graph capture and replay.
    workspace = (
        torch.empty(16384, dtype=torch.uint8, device=device)
        if torch.version.cuda
        else None
    )

    args = (
        output,
        hidden,
        w13,
        w2,
        topk_weights,
        topk_ids,
        sorted_ids,
        expert_ids,
        num_post,
        block_size,
    )
    op = (
        infini.ops.MoeFusedDense(*args, None, None)
        if torch.version.cuda and dtype == torch.bfloat16
        else infini.ops.moe_fused_dense
    )

    def run():
        op(*args, stream=get_stream(device), workspace=workspace)

    run()
    if device == "cuda" and torch.version.cuda:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        output.fill_(float("nan"))
        graph.replay()

    expected = _reference(hidden, w13, w2, topk_weights, topk_ids, block_size)
    torch.testing.assert_close(output, expected.to(dtype), rtol=rtol, atol=atol)


def test_qwen3_moe_tp8_shard(device):
    if device != "cuda":
        pytest.skip("requires a CUDA-compatible accelerator")
    torch.manual_seed(302)
    tokens, hidden_size, mid, experts, topk, tile = 3, 4096, 192, 128, 8, 16
    dtype = torch.bfloat16
    x = torch.randn(tokens, hidden_size, device=device, dtype=dtype)
    w13 = torch.randn(experts, 2 * mid, hidden_size, device=device, dtype=dtype)
    w13.mul_(hidden_size**-0.5)
    w2 = torch.randn(experts, hidden_size, mid, device=device, dtype=dtype)
    w2.mul_(mid**-0.5)
    ids = torch.stack([torch.randperm(experts)[:topk] for _ in range(tokens)]).to(
        device, torch.int32
    )
    weights = torch.rand(tokens, topk, device=device).softmax(-1)
    sorted_ids, blocks, count = _make_routing(ids, experts, tile, device)
    output = torch.empty_like(x)
    infini.ops.moe_fused_dense(
        output,
        x,
        w13,
        w2,
        weights,
        ids,
        sorted_ids,
        blocks,
        count,
        tile,
        stream=get_stream(device),
    )
    torch.testing.assert_close(
        output.float(),
        _reference(x, w13, w2, weights, ids, tile),
        rtol=0.03,
        atol=0.007,
    )


@pytest.mark.parametrize("tile,topk", [(16, 2), (32, 2), (64, 2), (64, 8)])
def test_routed_bf16_prefill(tile, topk, device):
    """Exercise multiple tiles, dropped routes, and a retained larger workspace."""
    if device != "cuda":
        pytest.skip("requires a CUDA-compatible accelerator")
    torch.manual_seed(235)
    tokens, h, mid, e = 97, 320 if topk == 8 else 256, 96, max(4, topk)
    opts = dict(device=device, dtype=torch.bfloat16)
    x = torch.randn(tokens, h, **opts)
    w13 = torch.randn(e, 2 * mid, h, **opts) * h**-0.5
    w2 = torch.randn(e, h, mid, **opts) * mid**-0.5
    ids = torch.randint(e, (tokens, topk), dtype=torch.int32)
    ids[:, 0] = 0
    weights = torch.rand(tokens, topk, device=device).softmax(-1)
    rows, blocks, count = _make_routing(ids, e, tile, "cpu")
    rows = torch.cat((rows, rows.new_full((4096,), ids.numel()))).to(device)
    blocks = torch.cat((blocks, blocks.new_full((4096 // tile,), -1))).to(device)
    count, ids = count.to(device), ids.to(device)
    out = torch.empty_like(x)
    for dropped in (False, True):
        if dropped:
            rows[rows == 0] = ids.numel()
        infini.ops.moe_fused_dense(
            out,
            x,
            w13,
            w2,
            weights,
            ids,
            rows,
            blocks,
            count,
            tile,
            stream=get_stream(device),
        )
        expected_weights = weights.clone()
        if dropped:
            expected_weights[0, 0] = 0
        ref = _reference(x, w13, w2, expected_weights, ids, tile)
        torch.testing.assert_close(out.float(), ref, atol=0.012, rtol=0.03)


def test_sparse_odd_projection_tails(device):
    """Exercise both the last unpaired output and the partial input stripes."""
    if device != "cuda":
        pytest.skip("requires a CUDA-compatible accelerator")
    torch.manual_seed(235)
    tokens, hidden, mid, experts, topk, tile = 3, 263, 197, 4, 2, 4
    opts = {"device": device, "dtype": torch.bfloat16}
    x = torch.randn(tokens, hidden, **opts)
    w13 = torch.randn(experts, 2 * mid, hidden, **opts) * 0.1
    w2 = torch.randn(experts, hidden, mid, **opts) * 0.1
    weights, ids = torch.rand(tokens, experts, device=device).softmax(-1).topk(topk)
    ids = ids.int()
    routing = _make_routing(ids, experts, tile, device)
    out = torch.empty_like(x)
    infini.ops.moe_fused_dense(
        out, x, w13, w2, weights, ids, *routing, tile, stream=get_stream(device)
    )

    # FP32 dot products, rounded at each BF16 projection/activation boundary.
    idx = ids.cpu().long()
    projected = w13.cpu()[idx].float() @ x.cpu().float()[:, None, :, None]
    gate, up = projected.bfloat16().float().chunk(2, dim=2)
    act = (torch.nn.functional.silu(gate) * up).bfloat16()
    down = (w2.cpu()[idx].float() @ act.float()).bfloat16()
    ref = (down.squeeze(-1).float() * weights.cpu().unsqueeze(-1)).sum(1)
    torch.testing.assert_close(out.cpu().float(), ref, atol=0.007, rtol=0.03)


@pytest.mark.parametrize("tokens", [1, 19])
def test_moe_after_large_prefill(tokens, device):
    if device != "cuda":
        pytest.skip("requires a CUDA-compatible accelerator")
    torch.manual_seed(235)
    experts, hidden, mid, topk, tile = 4, 32, 16, 2, 4
    opts = {"device": device, "dtype": torch.bfloat16}
    x = torch.randn(tokens, hidden, **opts)
    w13 = torch.randn(experts, 2 * mid, hidden, **opts) * 0.1
    w2 = torch.randn(experts, hidden, mid, **opts) * 0.1
    weights, ids = torch.rand(tokens, experts, device=device).softmax(-1).topk(topk)
    ids = ids.int()
    rows, blocks, count = _make_routing(ids, experts, tile, device)
    rows = torch.cat((rows, rows.new_full((512,), tokens * topk)))
    blocks = torch.cat((blocks, blocks.new_full((512 // tile,), -1)))
    out = torch.empty_like(x)
    infini.ops.moe_fused_dense(
        out,
        x,
        w13,
        w2,
        weights,
        ids,
        rows,
        blocks,
        count,
        tile,
        stream=get_stream(device),
    )
    torch.testing.assert_close(
        out.float(), _reference(x, w13, w2, weights, ids, tile), atol=0.007, rtol=0.03
    )


# ---------------------------------------------------------------------------
# The Triton kernels on every backend that has them, and the native gfx936
# kernels of the Hygon provider, with the routing of Clover: block size 16,
# top-k weights that sum to one, and routes spread over the experts or
# concentrated on a few by the block coreset of the model.

_NATIVE, _TRITON = 0, 10
_CLOVER_BLOCK = 16


def _clover_implementations(device, hidden, intermediate):
    """Returns `(implementation, native)`: the Triton kernels, and on Hygon the
    provider's slot 0, which takes `hidden` and `intermediate` that are
    multiples of 8 of at least 32 with its native kernels and leaves every
    other shape to the Triton kernels."""
    if device != "cuda":
        pytest.skip("requires a CUDA-like backend")
    active = infini.ops.MoeFusedDense.active_implementation_indices(device)
    native = (
        min(hidden, intermediate) >= 32 and hidden % 8 == 0 and intermediate % 8 == 0
    )
    pairs = []
    if torch.version.hip is not None and _NATIVE in active:
        if native or _TRITON in active:
            pairs.append((_NATIVE, native))
    if _TRITON in active:
        pairs.append((_TRITON, False))
    if not pairs:
        pytest.skip(f"requires the Triton or the Hygon provider, active={active}")
    return pairs


def _clover_inputs(n, topk, experts, hidden, intermediate, dtype, device, hot, dropped):
    """Inputs of one call. With `hot` > 0 that share of the routes goes to 16
    experts, which gives those experts several blocks; the first `dropped`
    routes of every token are invalidated."""
    scores = -torch.rand(n, experts, device=device)
    if hot > 0:
        crowded = torch.rand(n, experts, device=device) < hot
        scores[:, :16] += 2.0 * crowded[:, :16]
    top = scores.topk(topk, dim=-1)
    weights = top.values.softmax(-1).float().contiguous()
    ids = top.indices.int().contiguous()
    ids[:, :dropped] = -1
    hidden_states = torch.randn(n, hidden, device=device, dtype=dtype) * 0.2
    w13 = (
        torch.randn(experts, 2 * intermediate, hidden, device=device, dtype=dtype) * 0.1
    )
    w2 = torch.randn(experts, hidden, intermediate, device=device, dtype=dtype) * 0.1

    pairs = n * topk
    capacity = (
        pairs * _CLOVER_BLOCK
        if pairs < experts
        else pairs + experts * (_CLOVER_BLOCK - 1)
    )
    sorted_ids = torch.empty(capacity, device=device, dtype=torch.int32)
    expert_ids = torch.empty(
        (capacity + _CLOVER_BLOCK - 1) // _CLOVER_BLOCK,
        device=device,
        dtype=torch.int32,
    )
    num_post = torch.empty(1, device=device, dtype=torch.int32)
    infini.ops.moe_align_block_size(
        ids,
        None,
        experts,
        _CLOVER_BLOCK,
        sorted_ids,
        expert_ids,
        num_post,
        stream=get_stream(device),
    )
    return hidden_states, w13, w2, weights, ids, sorted_ids, expert_ids, num_post


def _clover_reference(hidden, w13, w2, weights, ids, round_projections):
    """Float32 throughout, with the activation rounded to the element type
    once. `round_projections` also rounds the gate and up projections, as the
    Triton kernels do. Routes outside `[0, experts)` contribute nothing."""
    dtype, n, intermediate = hidden.dtype, hidden.shape[0], w2.shape[2]
    topk = ids.shape[1]
    out = torch.zeros(n, hidden.shape[1], device=hidden.device, dtype=torch.float32)
    flat = ids.view(-1).long()
    tokens = torch.arange(n, device=hidden.device).repeat_interleave(topk)
    routed = weights.view(-1)
    for expert in flat.unique().tolist():
        if not 0 <= expert < w2.shape[0]:
            continue
        select = (flat == expert).nonzero().squeeze(-1)
        mid = hidden[tokens[select]].float() @ w13[expert].float().T
        if round_projections:
            mid = mid.to(dtype).float()
        gate, up = mid[:, :intermediate], mid[:, intermediate:]
        act = (torch.nn.functional.silu(gate) * up).to(dtype).float()
        out.index_add_(
            0, tokens[select], (act @ w2[expert].float().T) * routed[select, None]
        )
    return out


@pytest.mark.parametrize(
    "n, topk, experts, hidden, intermediate, dtype, hot, dropped",
    (
        # The per-rank shape of Clover-35B, routes spread or concentrated.
        (32, 8, 256, 2048, 256, torch.bfloat16, 0.0, 0),
        (1, 8, 256, 2048, 256, torch.bfloat16, 0.0, 0),
        (64, 8, 256, 2048, 256, torch.bfloat16, 0.8, 0),
        (32, 8, 256, 2048, 256, torch.float16, 0.0, 0),
        (32, 8, 256, 2048, 256, torch.bfloat16, 0.0, 3),
        # Rows and k steps that end inside a tile or a 16-byte unit.
        (20, 4, 16, 136, 40, torch.bfloat16, 0.0, 0),
        (5, 2, 8, 32, 32, torch.float16, 0.0, 0),
        (8, 4, 16, 132, 64, torch.bfloat16, 0.0, 0),
        (32, 8, 64, 192, 24, torch.bfloat16, 0.0, 0),
    ),
)
def test_moe_fused_dense_clover(
    n, topk, experts, hidden, intermediate, dtype, hot, dropped, device
):
    torch.manual_seed(29)
    cases = _clover_implementations(device, hidden, intermediate)
    tensors = _clover_inputs(
        n, topk, experts, hidden, intermediate, dtype, device, hot, dropped
    )
    hidden_states, w13, w2, weights, ids = tensors[:5]

    for implementation, native in cases:
        # The native kernels keep the gate and up projections in float32; the
        # Triton kernels also round them to the element type.
        expected = _clover_reference(
            hidden_states, w13, w2, weights, ids, round_projections=not native
        )
        output = torch.full_like(hidden_states, float("nan"))
        infini.ops.moe_fused_dense(
            output,
            *tensors,
            _CLOVER_BLOCK,
            stream=get_stream(device),
            implementation_index=implementation,
        )
        torch.cuda.synchronize()
        atol = 3e-3 if dtype == torch.bfloat16 else 1e-3
        torch.testing.assert_close(
            output.float(),
            expected,
            rtol=2.5e-2,
            atol=atol,
            msg=lambda m: f"implementation {implementation}: {m}",
        )
