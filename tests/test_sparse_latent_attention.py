import infini.ops
import pytest
import torch
from tests.utils import get_stream


@pytest.mark.parametrize(
    "heads,width,k",
    [
        (1, 17, 1),
        (8, 128, 17),
        (8, 512, 128),
        (8, 512, 640),
        (2, 512, 1024),
        (2, 512, 1025),
        (2, 504, 127),
        (2, 513, 31),
        (3, 768, 33),
        (1, 1024, 64),
    ],
)
def test_sparse_latent_attention(device, implementation_index, heads, width, k):
    rows = 7
    q = torch.randn(rows, heads, width, device=device, dtype=torch.bfloat16)
    kv = torch.randn(513, 1, width, device=device, dtype=q.dtype)
    ix = torch.randint(0, len(kv), (rows, 1, k), device=device, dtype=torch.int32)
    ix[0] = -1
    ix[1, :, 1:] = -1
    ix[2, :, ::3] = -1
    ix[3, :, 0] = len(kv)
    sink = torch.randn(heads, device=device, dtype=torch.float32)
    if heads > 1:
        sink[0] = float("inf")
        sink[1] = -float("inf")
    scale = width**-0.5
    out = torch.empty_like(q)
    infini.ops.sparse_latent_attention(
        q,
        kv,
        ix,
        sink,
        scale,
        out,
        stream=get_stream(q.device),
        implementation_index=implementation_index,
    )
    expected = torch.zeros_like(q)
    for i in range(rows):
        ids = ix[i, 0]
        keys = kv[ids[(ids >= 0) & (ids < len(kv))].long(), 0].float()
        if keys.numel():
            logits = q[i].float() @ keys.T * scale
            weights = torch.cat([logits, sink[:, None]], dim=1).softmax(1)
            weights[sink.isposinf()] = 0
            expected[i] = weights[:, :-1] @ keys
    torch.testing.assert_close(out, expected, rtol=0.01, atol=0.001)
    assert not out[0].count_nonzero()
