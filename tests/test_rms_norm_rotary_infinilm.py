import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize("dtype,dim", [(torch.float32, 128), (torch.bfloat16, 512)])
def test_rms_norm_rotary_infinilm(dtype, dim, device, implementation_index):
    x = torch.arange(1, dim + 1, dtype=torch.float32).to(dtype).reshape(1, dim)
    weight = torch.full((dim,), 0.5, dtype=dtype)
    out = torch.empty_like(x, dtype=torch.bfloat16, device=device)
    infini.ops._deepseek_v4.rms_norm_rotary_infinilm(
        x.to(device),
        weight.to(device),
        torch.tensor([0], device=device),
        torch.tensor([[0.0, 1.0]], device=device),
        1e-6,
        out,
        stream=get_stream(out.device),
        implementation_index=implementation_index,
    )
    expected = torch.nn.functional.rms_norm(x.float(), (dim,), weight.float(), 1e-6)
    expected[:, -2:] = expected[:, -2:].flip(1) * torch.tensor([-1.0, 1.0])
    torch.testing.assert_close(out.cpu(), expected.bfloat16())
