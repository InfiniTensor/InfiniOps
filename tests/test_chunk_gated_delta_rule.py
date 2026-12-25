"""Unit tests for the chunked-prefill gated delta rule operator.

The reference below mirrors the device kernel math: per (batch, value
head) a running state s[Dv, Dk] (one row per value dim) evolves as
    k_hat = l2norm(k)  (optional)
    q_hat = l2norm(q) * rsqrt(Dk)  (when l2norm, else rsqrt(Dk))
    decay = exp(g)
    v_new = beta * (v - decay * (s @ k_hat))
    s     = decay * s + outer(v_new, k_hat)
    out   = s @ q_hat
"""

import torch
import pytest

import infini.ops

from tests.utils import get_stream


if not hasattr(infini.ops, "chunk_gated_delta_rule"):
    pytest.skip(
        "`chunk_gated_delta_rule` is not available on this platform",
        allow_module_level=True,
    )


def _sanitize(*tensors):
    """MACA's host-to-device copy reports wrong stride metadata (the
    data itself is contiguous); the operator kernels index through the
    reported strides, so normalize every device tensor here."""
    return tuple(t.contiguous() if t.is_cuda else t for t in tensors)


def _reference(q, k, v, g, beta, initial_state, use_qk_l2norm):
    """q/k/v: [B, T, H, D]; g/beta: [B, T, H]; initial_state: [pool/B, H, Dv, Dk].

    Computed in float64 so the reference stays exact regardless of the
    session-wide TF32 matmul setting (`tests/conftest.py`) and does not
    itself become the source of float32 divergence.
    """
    if q.device.type == "npu":
        q, k, v, g, beta, initial_state = (
            tensor.cpu() for tensor in (q, k, v, g, beta, initial_state)
        )
    B, T, Hk, Dk = q.shape
    Hv = v.shape[2]
    ratio = Hv // Hk
    state = initial_state.to(torch.float64).clone()
    out = torch.empty_like(v, dtype=torch.float64)
    final = torch.empty_like(initial_state, dtype=torch.float64)

    scale = Dk**-0.5
    for b in range(B):
        for hv in range(Hv):
            hk = hv // ratio
            s = state[b, hv].clone()
            for t in range(T):
                qr = q[b, t, hk].to(torch.float64)
                kr = k[b, t, hk].to(torch.float64)
                decay = torch.exp(g[b, t, hv].to(torch.float64))
                beta_t = beta[b, t, hv].to(torch.float64)
                if use_qk_l2norm:
                    q_hat = qr * (torch.rsqrt(qr.square().sum() + 1e-6) * scale)
                    k_hat = kr * torch.rsqrt(kr.square().sum() + 1e-6)
                else:
                    q_hat = qr * scale
                    k_hat = kr
                projected = s @ k_hat
                v_new = beta_t * (v[b, t, hv].to(torch.float64) - decay * projected)
                s = decay * s + torch.outer(v_new, k_hat)
                out[b, t, hv] = s @ q_hat
            final[b, hv] = s
    return out, final


def _make_inputs(B, T, Hk, Hv, Dk, Dv, dtype, gate_dtype, device, seed=0):
    """Inputs follow the operator's production contract: q/k are l2-normalized
    per head unless `use_qk_l2norm` is set (then the kernel normalizes them
    itself). Feeding raw gaussian k would make the state recursion expand by
    a factor ~|k|^2 per token, which is numerically unstable for any
    float32 comparison. Scale keeps the state magnitude in a testable range.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randn(B, T, Hk, Dk, generator=gen)
    k = torch.randn(B, T, Hk, Dk, generator=gen)
    v = torch.randn(B, T, Hv, Dv, generator=gen)
    g = -torch.rand(B, T, Hv, generator=gen) * 0.1
    beta = torch.sigmoid(torch.randn(B, T, Hv, generator=gen))
    initial = torch.randn(B, Hv, Dv, Dk, generator=gen)
    q = q / q.square().sum(-1, keepdim=True).sqrt()
    k = k / k.square().sum(-1, keepdim=True).sqrt()
    initial = initial * 0.5
    return (
        q.to(dtype).to(device).contiguous(),
        k.to(dtype).to(device).contiguous(),
        v.to(dtype).to(device).contiguous(),
        g.to(gate_dtype).to(device).contiguous(),
        beta.to(gate_dtype).to(device).contiguous(),
        initial.to(dtype).to(device).contiguous(),
    )


@pytest.mark.parametrize("use_qk_l2norm", (False, True))
@pytest.mark.parametrize(
    "dtype, gate_dtype, rtol, atol",
    (
        # The kernel reduces the state matmuls in a different order than the
        # sequential reference; float32 recursion accumulates that rounding
        # difference, so the tolerance is a few ulps above the fp32 noise
        # floor rather than the tight per-op default.
        (torch.float32, torch.float32, 1e-4, 1e-4),
        (torch.float16, torch.float16, 2e-2, 2e-2),
        (torch.bfloat16, torch.bfloat16, 4e-2, 4e-2),
    ),
)
def test_chunk_gated_delta_rule(dtype, gate_dtype, use_qk_l2norm, rtol, atol, device):
    B, T, Hk, Hv, Dk, Dv = 2, 7, 1, 2, 64, 64
    q, k, v, g, beta, initial = _make_inputs(
        B, T, Hk, Hv, Dk, Dv, dtype, gate_dtype, device
    )
    out = torch.empty(B, T, Hv, Dv, dtype=dtype, device=device)
    final = torch.empty(B, Hv, Dv, Dk, dtype=dtype, device=device)

    infini.ops.chunk_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        initial,
        out=out,
        final_state=final,
        use_qk_l2norm=use_qk_l2norm,
        chunk_size=64,
        stream=get_stream(device),
    )

    ref_out, ref_final = _reference(q, k, v, g, beta, initial, use_qk_l2norm)
    torch.testing.assert_close(out, ref_out.to(out), rtol=rtol, atol=atol)
    torch.testing.assert_close(final, ref_final.to(final), rtol=rtol, atol=atol)


@pytest.mark.parametrize(
    "dtype, gate_dtype, rtol, atol",
    (
        (torch.float32, torch.float32, 1e-4, 1e-4),
        (torch.bfloat16, torch.bfloat16, 4e-2, 4e-2),
    ),
)
def test_chunk_gated_delta_rule_state_pool(dtype, gate_dtype, rtol, atol, device):
    """Indexed state pool: two sequences read distinct slots and write
    their final states to other slots; untouched slots keep their values."""
    B, T, Hk, Hv, Dk, Dv = 2, 5, 1, 1, 64, 64
    q, k, v, g, beta, _ = _make_inputs(
        B, T, Hk, Hv, Dk, Dv, dtype, gate_dtype, device, seed=3
    )
    pool = 4
    state_pool = torch.randn(pool, Hv, Dv, Dk).to(dtype).to(device)
    initial_indices = torch.tensor((1, 3), dtype=torch.int32, device=device)
    final_indices = torch.tensor((2, 0), dtype=torch.int32, device=device)
    out = torch.empty(B, T, Hv, Dv, dtype=dtype, device=device)
    before = state_pool.clone()

    infini.ops.chunk_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        state_pool,
        initial_state_indices=initial_indices,
        final_state_indices=final_indices,
        out=out,
        use_qk_l2norm=False,
        chunk_size=64,
        stream=get_stream(device),
    )

    ref_out, _ = _reference(
        q, k, v, g, beta, state_pool[initial_indices.long()].clone(), False
    )
    torch.testing.assert_close(out, ref_out.to(out), rtol=rtol, atol=atol)
    ref0, final0 = _reference(
        q[0:1],
        k[0:1],
        v[0:1],
        g[0:1],
        beta[0:1],
        state_pool[1:2].clone(),
        False,
    )
    ref1, final1 = _reference(
        q[1:2],
        k[1:2],
        v[1:2],
        g[1:2],
        beta[1:2],
        state_pool[3:4].clone(),
        False,
    )
    # Seq0 read slot 1 and wrote its final state to slot 2.
    torch.testing.assert_close(
        state_pool[2], final0[0].to(state_pool), rtol=rtol, atol=atol
    )
    # Seq1 read slot 3 and wrote its final state to slot 0.
    torch.testing.assert_close(
        state_pool[0], final1[0].to(state_pool), rtol=rtol, atol=atol
    )
    # Untouched slots 1 and 3 keep their original values.
    torch.testing.assert_close(state_pool[1], before[1])
    torch.testing.assert_close(state_pool[3], before[3])


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_chunk_gated_delta_rule_ascend_packed_tail_and_swapped_slots(
    dtype, device, implementation_index
):
    if device != "npu" or implementation_index != 1:
        pytest.skip("requires Ascend slot 1")

    q, k, v, g, beta, _ = _make_inputs(
        1, 129, 2, 4, 64, 64, dtype, torch.float32, device, seed=18
    )
    # This gate input exercises signed decay differences, including positive values.
    g = g + 0.03
    pool = torch.randn(3, 4, 64, 64, generator=torch.Generator().manual_seed(11))
    pool = pool.to(device=device, dtype=dtype)
    before = pool.clone()
    out = torch.empty_like(v)
    offsets = torch.tensor([0, 65, 129], device=device, dtype=torch.int64)
    read_slots = torch.tensor([0, 1], device=device, dtype=torch.int32)
    write_slots = torch.tensor([1, 0], device=device, dtype=torch.int64)

    infini.ops.chunk_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        pool,
        cu_seqlens=offsets,
        initial_state_indices=read_slots,
        final_state_indices=write_slots,
        out=out,
        use_qk_l2norm=True,
        chunk_size=64,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )

    rtol, atol = (1e-4, 1e-4) if dtype == torch.float32 else (4e-2, 4e-2)
    for begin, end, read, write in ((0, 65, 0, 1), (65, 129, 1, 0)):
        ref_out, ref_state = _reference(
            q[:, begin:end],
            k[:, begin:end],
            v[:, begin:end],
            g[:, begin:end],
            beta[:, begin:end],
            before[read : read + 1],
            True,
        )
        torch.testing.assert_close(
            out[:, begin:end], ref_out.to(out), rtol=rtol, atol=atol
        )
        torch.testing.assert_close(
            pool[write], ref_state[0].to(pool), rtol=rtol, atol=atol
        )

    torch.testing.assert_close(pool[2], before[2], rtol=0, atol=0)


@pytest.mark.parametrize(
    "case, message",
    (
        ("short_offsets", "cu_seqlens"),
        ("short_read_slots", "initial_state_indices"),
        ("strided_read_slots", "initial_state_indices"),
        ("float_write_slots", "final_state_indices"),
        ("missing_destination", "exactly one"),
        ("both_destinations", "exactly one"),
        ("overlapping_out", "must not overlap"),
    ),
)
def test_chunk_gated_delta_rule_ascend_rejects_invalid_arguments(
    case, message, device, implementation_index
):
    if device != "npu" or implementation_index != 1:
        pytest.skip("requires Ascend slot 1")

    q, k, v, g, beta, state = _make_inputs(
        2, 4, 1, 1, 64, 64, torch.float32, torch.float32, device
    )
    before = state.clone()
    out = torch.zeros_like(v)
    final = torch.zeros_like(state)
    options = {"final_state": final}

    if case == "short_offsets":
        q, k, v, g, beta, out = (tensor[:1] for tensor in (q, k, v, g, beta, out))
        options["cu_seqlens"] = torch.tensor([0], dtype=torch.int64, device=device)
    elif case == "short_read_slots":
        options["initial_state_indices"] = torch.tensor([0], device=device)
    elif case == "strided_read_slots":
        options["initial_state_indices"] = torch.arange(4, device=device)[::2]
    elif case == "float_write_slots":
        options = {"final_state_indices": torch.zeros(2, device=device)}
    elif case == "missing_destination":
        options = {}
    elif case == "both_destinations":
        options["final_state_indices"] = torch.arange(2, device=device)
    elif case == "overlapping_out":
        buffer = torch.zeros(2, 5, 1, 64, device=device)
        v, out = buffer[:, :-1], buffer[:, 1:]

    with pytest.raises(RuntimeError, match=message):
        infini.ops.chunk_gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            state,
            out=out,
            use_qk_l2norm=False,
            chunk_size=2,
            stream=get_stream(device),
            implementation_index=implementation_index,
            **options,
        )

    torch.testing.assert_close(state, before, rtol=0, atol=0)
    torch.testing.assert_close(out, torch.zeros_like(out), rtol=0, atol=0)
    torch.testing.assert_close(final, torch.zeros_like(final), rtol=0, atol=0)


def test_chunk_gated_delta_rule_ascend_decay_after_reset(device, implementation_index):
    if device != "npu" or implementation_index != 1:
        pytest.skip("requires Ascend slot 1")

    q = torch.zeros(1, 2, 1, 64, device=device)
    q[..., 0] = 1
    k = q.clone()
    v = q.clone()
    g = torch.tensor([[[-1e8], [-1.0]]], device=device)
    beta = torch.tensor([[[1.0], [0.0]]], device=device)
    state = torch.zeros(1, 1, 64, 64, device=device)
    out = torch.empty_like(v)
    final = torch.empty_like(state)
    infini.ops.chunk_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        state,
        out=out,
        final_state=final,
        use_qk_l2norm=False,
        chunk_size=2,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    ref_out, ref_final = _reference(q, k, v, g, beta, state, False)
    torch.testing.assert_close(out, ref_out.to(out), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(final, ref_final.to(final), rtol=1e-5, atol=1e-6)


def test_chunk_gated_delta_rule_packed_tile_boundaries(device):
    if device != "cuda" or not torch.version.cuda:
        pytest.skip("NVIDIA packed BF16 kernel")
    offsets = [0, 1, 16, 32, 49, 82]
    q, k, v, g, beta, _ = _make_inputs(
        1, offsets[-1], 1, 2, 128, 128, torch.bfloat16, torch.float32, device, seed=19
    )
    state = torch.randn(10, 2, 128, 128, device=device, dtype=q.dtype)
    before = state.clone()
    indices = torch.arange(5, dtype=torch.int32, device=device)
    out = torch.empty_like(v)
    infini.ops.chunk_gated_delta_rule(
        q,
        k,
        v,
        g,
        beta,
        state,
        cu_seqlens=torch.tensor(offsets, dtype=torch.int32, device=device),
        initial_state_indices=indices,
        final_state_indices=indices + 5,
        out=out,
        use_qk_l2norm=True,
        chunk_size=64,
        stream=get_stream(device),
    )
    torch.testing.assert_close(state[:5], before[:5])
    for row, (start, end) in enumerate(zip(offsets, offsets[1:])):
        ref, final = _reference(
            *(x[:, start:end] for x in (q, k, v, g, beta)), before[row : row + 1], True
        )
        torch.testing.assert_close(
            out[:, start:end], ref.to(q.dtype), rtol=0.04, atol=0.04
        )
        torch.testing.assert_close(
            state[5 + row], final[0].to(q.dtype), rtol=0.04, atol=0.04
        )
