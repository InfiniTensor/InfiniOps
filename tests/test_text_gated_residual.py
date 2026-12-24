import infini.ops
import pytest
import torch
import torch.nn.functional as F

from tests.utils import get_stream


@pytest.mark.parametrize("tokens,gate,scale", [(1, True, True), (3, False, False), (29, True, False), (3, False, True)])
def test_text_gated_residual(device, implementation_index, tokens, gate, scale):
    if device != "npu" or not hasattr(infini.ops, "TextGatedResidual"):
        pytest.skip("Requires Ascend TextGatedResidual")
    generator = torch.Generator().manual_seed(37)

    def rand(*shape):
        return torch.randn(*shape, generator=generator).bfloat16()

    x = rand(1, tokens, 8192)
    down = rand(256, 8192) * 0.01
    up = rand(8192, 256) * 0.04
    w = rand(4, 8192) * 0.02 if gate else None
    gamma = rand(8192).float() * 0.1 if scale else None
    norm = F.rms_norm(x.float().view(1, tokens, 4, 2048), (2048,), eps=1e-6).view_as(x)
    if scale:
        norm *= 1 + gamma
    norm = norm.bfloat16().float()
    activation = F.silu(F.linear(norm, down.float()) / 4)
    ref = (F.linear(activation, up.float()).sigmoid() * norm).view(1, tokens, 4, 2048).mean(2)
    out = torch.empty_like(ref, dtype=x.dtype, device=device)
    inject = torch.empty(1, tokens, 4, dtype=x.dtype, device=device) if gate else None
    inputs = [t.to(device) if t is not None else None for t in (x, down, up, w, gamma)]
    for slot in (implementation_index, None):
        infini.ops.text_gated_residual(
            *inputs[:4], 4, inputs[4], 1e-6, out, inject,
            stream=get_stream(device), implementation_index=slot,
        )
        torch.testing.assert_close(out.cpu().float(), ref, atol=0.01, rtol=0.02)
        if gate:
            expected = 2 * torch.sigmoid(F.linear(norm, w.float()) / 4)
            torch.testing.assert_close(inject.cpu().float(), expected, atol=0.01, rtol=0.02)


def test_text_gated_residual_invalid_shape(device):
    if device != "npu" or not hasattr(infini.ops, "TextGatedResidual"):
        pytest.skip("Requires Ascend TextGatedResidual")
    x = torch.zeros((1, 1, 8192), dtype=torch.bfloat16, device=device)
    down = x.new_empty(256, 8192)
    up = x.new_empty(8192, 256)
    with pytest.raises((ValueError, RuntimeError), match="invalid mixed shape"):
        infini.ops.text_gated_residual(
            x, down, up, None, 4, None, 1e-6, x.new_empty(1, 1, 2047), None,
            stream=get_stream(device),
        )
