"""Moore group-quantized SiLU activation contract."""

import pytest
import torch

pytest.importorskip("torch_musa")
import infini.ops as ops

from tests.utils import get_stream

pytestmark = pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA required")


@pytest.mark.parametrize("rows", [4, 32, 128, 257, 32768])
@pytest.mark.parametrize("dispatch", [{}, {"implementation_index": 0}])
def test_moore_silu_and_mul_per_block_quant_qwen(rows, dispatch):
    torch.manual_seed(731)
    dev = "musa"
    stream = get_stream(dev)
    x = torch.randn((rows, 384), device=dev).bfloat16()
    x[0] = 0
    x[-1, 0] = 512
    y = torch.empty((rows, 192), device=dev, dtype=torch.int8)
    scales = torch.empty((rows, 1), device=dev)
    ops.silu_and_mul_per_block_quant(
        x, None, 192, torch.int8, False, y, scales, **dispatch, stream=stream
    )
    act = torch.empty_like(y, dtype=torch.bfloat16)
    ref = torch.empty_like(y)
    ref_scale = torch.empty_like(scales)
    ops.silu_and_mul(x, act, stream=stream)
    ops.per_channel_quant_i8(act, ref, ref_scale, stream=stream)
    torch.testing.assert_close(y, ref, rtol=0, atol=0)
    torch.testing.assert_close(scales, ref_scale, rtol=0, atol=0)


@pytest.mark.parametrize("group", [64, 128])
@pytest.mark.parametrize("transpose", [True, False])
def test_moore_silu_and_mul_per_block_quant_groups(group, transpose):
    torch.manual_seed(76)
    dev = "musa"
    x = torch.randn(17, 6 * group).bfloat16()
    x[0] = 0
    y = torch.empty((17, 3 * group), device=dev, dtype=torch.int8)
    scales = (
        torch.empty((3, 17), device=dev).T
        if transpose
        else torch.empty((17, 3), device=dev)
    )
    src = x.to(dev)
    ops.silu_and_mul_per_block_quant(
        src,
        group_size=group,
        quant_dtype=torch.int8,
        is_scale_transposed=transpose,
        output=y,
        scales=scales,
        stream=get_stream(dev),
    )
    gate, up = x.float().chunk(2, -1)
    ref = (torch.nn.functional.silu(gate) * up).reshape(17, 3, group)
    ref_scale = (ref.abs().amax(-1) / 127).clamp_min(torch.finfo(torch.float32).eps)
    torch.testing.assert_close(scales.cpu(), ref_scale, rtol=2e-6, atol=1e-12)
    assert (
        y.cpu().view_as(ref).float() - ref / ref_scale[..., None]
    ).abs().max() < 0.5001


@pytest.mark.parametrize("dispatch", [{}, {"implementation_index": 0}])
@pytest.mark.parametrize(
    "case", ["bound", "group", "dtype", "output", "stride", "scale", "empty"]
)
def test_unsupported_activation(case, dispatch):
    x = torch.randn(4, 384, device="musa", dtype=torch.bfloat16)
    y = torch.empty(4, 192, device="musa", dtype=torch.int8)
    scales = torch.empty(4, 1, device="musa")
    group = 192
    dtype = torch.int8
    bound = None
    if case == "bound":
        bound = torch.ones(1, device="musa")
    elif case == "group":
        group = 32
    elif case == "dtype":
        dtype = torch.float16
    elif case == "output":
        y = y[:, :64]
    elif case == "stride":
        x = x.t().contiguous().t()
    elif case == "scale":
        scales = scales.half()
    elif case == "empty":
        x, y, scales = x[:0], y[:0], scales[:0]
    with pytest.raises((ValueError, RuntimeError)):
        ops.silu_and_mul_per_block_quant(
            x,
            bound,
            group,
            dtype,
            False,
            y,
            scales,
            **dispatch,
            stream=get_stream("musa"),
        )


def test_activation_stream_replay():
    stream = torch.musa.Stream()
    with torch.musa.stream(stream):
        raw = get_stream("musa")
        x = torch.ones(32, 384, device="musa", dtype=torch.bfloat16)
        y = torch.empty(32, 192, device="musa", dtype=torch.int8)
        scales = torch.empty(32, 1, device="musa")
        args = x, None, 192, torch.int8, False, y, scales
        ops.silu_and_mul_per_block_quant(*args, stream=raw)
        assert torch.all(y == 127)
        graph = torch.musa.MUSAGraph()
        with torch.musa.graph(graph, stream=stream):
            ops.silu_and_mul_per_block_quant(*args, implementation_index=0, stream=raw)
        x[:, 192:].neg_()
        graph.replay()
        stream.synchronize()
        assert torch.all(y == -127)
