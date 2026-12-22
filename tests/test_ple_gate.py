import infini.ops
import pytest
import torch
import torch.nn.functional as F

from tests.utils import get_stream

if not hasattr(infini.ops, "PleGate"):
    pytest.skip("`PleGate` is not available on this platform", allow_module_level=True)

EPS = 1e-6


def _rms(x, w):
    return (F.rms_norm(x.float(), (x.size(-1),), eps=EPS) * w.float()).to(x.dtype)


def test_ple_gate(device, implementation_index):
    h = 128
    key, hidden, v = (
        (torch.randn(2, 2 * h, device=device) * 0.2).bfloat16(),
        (torch.randn(2, 2 * h, device=device) * 0.2).bfloat16(),
        (torch.randn(2, h, device=device) * 0.2).bfloat16(),
    )
    wk, wq, wc = (
        (torch.randn(2 * h, device=device) * 0.2).bfloat16(),
        (torch.randn(2 * h, device=device) * 0.2).bfloat16(),
        (torch.randn(2 * h, device=device) * 0.2).bfloat16(),
    )
    y, z = (torch.empty_like(key), torch.empty_like(key))
    infini.ops.ple_gate(
        key,
        v,
        hidden,
        wk,
        wq,
        wc,
        EPS,
        y,
        z,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    k = _rms(key.view(2, 2, h), 1 + wk.view(2, h).float())
    q = _rms(hidden.view(2, 2, h), 1 + wq.view(2, h).float())
    dot = (k * q).sum(-1, keepdim=True) / h**0.5
    score = (dot.sign() * dot.abs().clamp_min(1e-06).sqrt()).sigmoid()
    expected = score * v[:, None]
    torch.testing.assert_close(
        y.view_as(expected).float(), expected.float(), rtol=0.02, atol=0.003
    )
    torch.testing.assert_close(
        z.view_as(expected).float(),
        _rms(expected, 1 + wc.view(2, h).float()).float(),
        rtol=0.02,
        atol=0.003,
    )
