import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize("rows", [2, 32])
@pytest.mark.parametrize("accumulate", [False, True])
def test_i8_gemm_nz_bf16_scale(device, rows, accumulate):
    if device != "npu":
        pytest.skip("Ascend NZ weight layout")

    k, n = 4096, 512
    weight = torch.randint(-110, 111, (n, k), dtype=torch.int8).to(device).t()
    nz = weight.view(k // 16, 16, n // 32, 32).permute(2, 0, 1, 3).contiguous()
    scale = (torch.rand(n, 1) * 0.01 + 0.001).bfloat16().to(device)
    original = scale.float()
    xs = torch.empty(0) if accumulate else torch.rand(rows, 1) * 0.01 + 0.001
    xs = xs.to(device)
    dtype = torch.int32 if accumulate else torch.bfloat16
    expected = torch.empty(rows, n, device=device, dtype=dtype)
    actual = torch.empty_like(expected)
    x = torch.randint(-110, 111, (rows, k), dtype=torch.int8).to(device)

    def compare_layouts():
        stream = get_stream(x.device)
        infini.ops.i8_gemm(expected, x, xs, weight, original, None, stream=stream)
        infini.ops.i8_gemm(actual, x, xs, nz, scale, None, stream=stream)

    compare_layouts()
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=torch.npu.Stream()):
        compare_layouts()
    for offset in (1, 4):
        x.copy_(x.roll(offset, 1))
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("rows", (4, 16))
def test_moore_decode_bias(device, rows):
    if device != "musa":
        pytest.skip("Moore scaled INT8 projection")
    n, k = 3072, 8192
    x = torch.randint(-127, 128, (rows, k), dtype=torch.int8)
    w = torch.randint(-127, 128, (n, k), dtype=torch.int8)
    xs = torch.rand(rows, 1) * 0.002
    ws = torch.rand(n, 1) * 0.002
    bias = torch.randn(rows, n, dtype=torch.bfloat16, device=device)
    reference = (x.int() @ w.int().T).float() * xs * ws.T
    out = torch.empty_like(bias)
    x, w = x.to(device), w.to(device)
    xs, ws = xs.to(device), ws.to(device)
    for b in (bias[0].expand_as(bias), bias[-1].expand_as(bias)):
        infini.ops.i8_gemm(out, x, xs, w.T, ws, b, stream=get_stream(out.device))
        expected = (reference + b.cpu()).bfloat16()
        torch.testing.assert_close(out.cpu(), expected, rtol=0.008, atol=0.001)
    # A dense matrix cannot be passed to the vector-only bias epilogue.
    # The generic int32 path needs a workspace supplied by the graph owner.
    with pytest.raises(ValueError, match="requires caller workspace"):
        infini.ops.i8_gemm(out, x, xs, w.T, ws, bias, stream=get_stream(out.device))
