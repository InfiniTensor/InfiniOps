import infini.ops
import pytest
import torch

from tests.utils import (
    Payload,
    cuda_family_platform,
    empty_strided,
    get_stream,
    randn_strided,
)

_FLOAT_DTYPE_CASES = (
    (torch.float32, 1e-6, 1e-6),
    (torch.float16, 1e-3, 1e-3),
    (torch.bfloat16, 1e-2, 5e-3),
)

_SHAPES = (
    (13, 4),
    (13, 4, 4),
    (16, 5632),
    (4, 4, 5632),
)


_HALF_CASES = (32, 64)


def _reference_rope(x, positions, sin_table, cos_table, is_neox):
    # x: [seq, heads, 2*half]; positions: [seq] int64
    half = x.shape[-1] // 2
    seq, heads = x.shape[0], x.shape[1]
    x32 = x.float()
    out = torch.empty_like(x32)
    for s in range(seq):
        row = int(positions[s].item())
        sin_t = sin_table[row].float()
        cos_t = cos_table[row].float()
        for h in range(heads):
            if is_neox:
                x1 = x32[s, h, :half]
                x2 = x32[s, h, half:]
                out[s, h, :half] = x1 * cos_t - x2 * sin_t
                out[s, h, half:] = x1 * sin_t + x2 * cos_t
            else:
                for i in range(half):
                    x0 = x32[s, h, 2 * i]
                    x1 = x32[s, h, 2 * i + 1]
                    out[s, h, 2 * i] = x0 * cos_t[i] - x1 * sin_t[i]
                    out[s, h, 2 * i + 1] = x0 * sin_t[i] + x1 * cos_t[i]
    return out


@pytest.mark.auto_act_and_assert
@pytest.mark.parametrize("seq, heads, half", ((4, 2, 32), (1, 8, 64), (3, 1, 16)))
@pytest.mark.parametrize("is_neox", (True, False))
@pytest.mark.parametrize("dtype, rtol, atol", _FLOAT_DTYPE_CASES)
def test_separate_table_rope(seq, heads, half, is_neox, dtype, device, rtol, atol):
    torch.manual_seed(7)
    table_rows = 128
    x = randn_strided((seq, heads, 2 * half), None, dtype=dtype, device=device)
    positions = torch.arange(seq, device=device, dtype=torch.int64)
    sin_table = torch.randn(table_rows, half, device=device, dtype=dtype)
    cos_table = torch.randn(table_rows, half, device=device, dtype=dtype)
    out = empty_strided((seq, heads, 2 * half), None, dtype=dtype, device=device)

    return Payload(
        lambda x, positions, sin_table, cos_table, out: _separate_table_rope(
            x, positions, sin_table, cos_table, is_neox, out
        ),
        lambda x, positions, sin_table, cos_table, out: _torch_rope(
            x, positions, sin_table, cos_table, is_neox, out
        ),
        (x, positions, sin_table, cos_table, out),
        {},
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.auto_act_and_assert
@pytest.mark.parametrize("batch, seq, heads, half", ((3, 4, 2, 32),))
@pytest.mark.parametrize("is_neox", (True, False))
@pytest.mark.parametrize("dtype, rtol, atol", _FLOAT_DTYPE_CASES)
def test_separate_table_rope_rank4_shared_positions(
    batch, seq, heads, half, is_neox, dtype, device, rtol, atol
):
    # Rank-4 input ([batch, seq, heads, 2*half]) with 1D positions: every
    # batch shares the position row, but each batch must still read its OWN
    # input rows. This is the shape that regressed when the batch offset
    # was computed from the positions flag instead of the batch counter
    # (all batches silently processed batch 0).
    torch.manual_seed(11)
    table_rows = 128
    x = randn_strided((batch, seq, heads, 2 * half), None, dtype=dtype, device=device)
    positions = torch.arange(seq, device=device, dtype=torch.int64)
    sin_table = torch.randn(table_rows, half, device=device, dtype=dtype)
    cos_table = torch.randn(table_rows, half, device=device, dtype=dtype)
    out = empty_strided((batch, seq, heads, 2 * half), None, dtype=dtype, device=device)

    def _expected(x, positions, sin_table, cos_table, out):
        # Reference: run the rank-3 reference per batch (positions shared).
        for b in range(x.shape[0]):
            out[b] = _reference_rope(x[b], positions, sin_table, cos_table, is_neox)
        return out

    return Payload(
        lambda x, positions, sin_table, cos_table, out: _separate_table_rope(
            x, positions, sin_table, cos_table, is_neox, out
        ),
        _expected,
        (x, positions, sin_table, cos_table, out),
        {},
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.parametrize(
    "dtype,index_dtype",
    (
        (torch.float32, torch.int32),
        (torch.float64, torch.int64),
        (torch.float32, torch.int16),
        (torch.float32, torch.uint8),
    ),
)
def test_separate_table_rope_hygon_dispatch(device, dtype, index_dtype):
    if (
        device != "cuda"
        or cuda_family_platform(infini.ops.SeparateTableRope) != "hygon"
    ):
        pytest.skip("Requires the Hygon native provider")

    x = torch.randn(4, 2, 64, dtype=dtype, device=device)
    positions = torch.arange(4, dtype=index_dtype, device=device)
    sin = torch.zeros(4, 32, dtype=dtype, device=device)
    cos = torch.ones_like(sin)
    out = torch.empty_like(x)
    if dtype == torch.float64 or index_dtype not in (torch.int32, torch.int64):
        with pytest.raises(ValueError, match="no active operator implementation"):
            _separate_table_rope(x, positions, sin, cos, True, out)
        return

    _separate_table_rope(x, positions, sin, cos, True, out)
    torch.testing.assert_close(out, x, rtol=0, atol=0)


def _separate_table_rope(x, positions, sin_table, cos_table, is_neox, out, **kwargs):
    infini.ops.separate_table_rope(
        x,
        positions,
        sin_table,
        cos_table,
        is_neox,
        out,
        stream=get_stream(x.device),
        **kwargs,
    )

    return out


def _torch_rope(x, positions, sin_table, cos_table, is_neox, out):
    res = _reference_rope(x, positions, sin_table, cos_table, is_neox)
    out.copy_(res.to(out.dtype))

    return out
