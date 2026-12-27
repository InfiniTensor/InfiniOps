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
