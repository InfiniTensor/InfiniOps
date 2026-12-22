import infini.ops
import pytest

import torch
from tests.utils import get_stream


@pytest.mark.parametrize("swiglu", (False, True))
@pytest.mark.parametrize("groups", (1, 3))
@pytest.mark.parametrize("rows", (9, 48, 49))
def test_smooth_quant_int8(device, swiglu, groups, rows):
    if device != "mlu" or not hasattr(
        getattr(infini.ops, "_deepseek_v4", None), "smooth_quant_int8"
    ):
        pytest.skip("requires Cambricon DeepSeek V4 SmoothQuant")
    width = 1024
    x = torch.randn(rows, width * (2 if swiglu else 1), dtype=torch.bfloat16)
    x[0].zero_()
    smooth = torch.rand(groups, width).bfloat16() + 0.8
    weights = torch.rand(rows).bfloat16() if swiglu else None
    offsets = torch.tensor([0, 2, 2, rows], dtype=torch.int32) if groups == 3 else None
    out = torch.empty(rows, width, dtype=torch.int8, device=device)
    scale = torch.empty(rows, dtype=torch.float32, device=device)
    limit = 2.0 if swiglu else None
    infini.ops._deepseek_v4.smooth_quant_int8(
        x.to(device),
        smooth.to(device),
        offsets.to(device) if offsets is not None else None,
        limit,
        weights.to(device) if weights is not None else None,
        out,
        scale,
        stream=get_stream(out.device),
    )
    if swiglu:
        gate, up = x.float().chunk(2, dim=1)
        x = (
            torch.nn.functional.silu(gate.clamp(max=limit)) * up.clamp(-limit, limit)
        ).bfloat16()
    group_ids = (
        torch.tensor([0, 0] + [2] * (rows - 2))
        if groups == 3
        else torch.zeros(rows, dtype=torch.long)
    )
    transformed = x.float() * smooth[group_ids].float()
    expected_scale = transformed.abs().amax(dim=1) / 127
    expected_scale[0] = 1.0
    if weights is not None:
        transformed *= weights[:, None].float()
        expected_scale *= weights.float()
    torch.testing.assert_close(scale.cpu(), expected_scale, atol=1e-6, rtol=5e-3)
    error = (out.cpu().float() * scale.cpu()[:, None] - transformed).abs()
    # Nearest rounding has a half-step error. Allow one BF16 rounding step
    # around the device SwiGLU result before its SmoothQuant multiply.
    activation_error = transformed.abs() / 128 if swiglu else 0
    bound = 0.5 * scale.cpu()[:, None] + activation_error + 1e-5
    assert torch.all(error <= bound), (error - bound).max().item()


@pytest.mark.parametrize("width", [256, 1024, 4096])
@pytest.mark.parametrize("rows", [4, 16, 49])
def test_unsmoothed_matches_unit_scales(device, width, rows):
    op = getattr(getattr(infini.ops, "_deepseek_v4", None), "smooth_quant_int8", None)
    if device != "mlu" or op is None:
        pytest.skip("requires Cambricon DeepSeek V4 SmoothQuant")
    x = torch.randn(rows, width, dtype=torch.bfloat16)
    x[0].zero_()
    x = x.to(device)

    def run(smooth):
        y = torch.empty_like(x, dtype=torch.int8)
        scales = torch.empty(rows, dtype=torch.float32, device=device)
        op(x, smooth, None, None, None, y, scales, stream=get_stream(y.device))
        return y.cpu(), scales.cpu()

    reference = run(torch.ones(1, width, dtype=x.dtype, device=device))
    actual = run(None)
    for a, b in zip(reference, actual):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


@pytest.mark.parametrize("swiglu", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("rows", [23, 179])
def test_unit_expert_offsets(device, swiglu, weighted, rows):
    op = getattr(getattr(infini.ops, "_deepseek_v4", None), "smooth_quant_int8", None)
    if device != "mlu" or op is None:
        pytest.skip("requires Cambricon DeepSeek V4 SmoothQuant")
    if weighted and not swiglu:
        pytest.skip("row weights require SwiGLU")
    width = 2048 if swiglu else 4096
    x = torch.randn(rows, width * (2 if swiglu else 1), dtype=torch.bfloat16)
    x[1].zero_()
    x = x.to(device)
    valid = rows - 5
    ends = torch.tensor([0, 4, 4, valid], dtype=torch.int32, device=device)
    weights = torch.rand(rows, dtype=x.dtype, device=device) if weighted else None

    def run(smooth):
        y = torch.full((rows, width), 42, dtype=torch.int8, device=device)
        scales = torch.full((rows,), -1.0, dtype=torch.float32, device=device)
        op(
            x,
            smooth,
            ends,
            7.0 if swiglu else None,
            weights,
            y,
            scales,
            stream=get_stream(y.device),
        )
        return y.cpu(), scales.cpu()

    reference = run(torch.ones(3, width, dtype=x.dtype, device=device))
    actual = run(None)
    for a, b in zip(reference, actual):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert (actual[0][valid:] == 42).all()
    assert (actual[1][valid:] == -1).all()
