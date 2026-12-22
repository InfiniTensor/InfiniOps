import infini.ops
import pytest

import torch
from tests.utils import get_stream


@pytest.mark.parametrize("overlap", (False, True))
def test_kv_compress_rms_norm(device, overlap):
    if device != "mlu" or not hasattr(
        getattr(infini.ops, "_deepseek_v4", None), "kv_compress_rms_norm"
    ):
        pytest.skip("requires the Cambricon DeepSeek V4 compressor operator")

    batch, seq, dim, ratio = 2, 14, 128, 4
    width = dim * (2 if overlap else 1)
    kv = torch.randn(batch, seq, width, dtype=torch.bfloat16)
    scores = torch.randn_like(kv) * 2
    ape = torch.randn(ratio, width, dtype=kv.dtype)
    norm_weight = torch.randn(dim, dtype=kv.dtype)
    epsilon = 1e-6
    out = torch.empty(batch, seq // ratio, dim, dtype=kv.dtype, device=device)
    infini.ops._deepseek_v4.kv_compress_rms_norm(
        kv.to(device),
        scores.to(device),
        ape.to(device),
        norm_weight.to(device),
        ratio,
        epsilon,
        out,
        stream=get_stream(out.device),
    )

    reference = []
    logits = scores.float() + ape.float()[torch.arange(seq) % ratio]
    for block in range(seq // ratio):
        section = slice(block * ratio, (block + 1) * ratio)
        block_kv = kv[:, section, -dim:].float()
        block_logits = logits[:, section, -dim:]
        if overlap and block:
            prev = slice((block - 1) * ratio, block * ratio)
            block_kv = torch.cat((kv[:, prev, :dim].float(), block_kv), dim=1)
            block_logits = torch.cat((logits[:, prev, :dim], block_logits), dim=1)
        pooled = (block_kv * block_logits.softmax(1)).sum(1).to(kv.dtype).float()
        pooled *= (pooled.square().mean(-1, keepdim=True) + epsilon).rsqrt()
        reference.append((pooled * norm_weight).to(kv.dtype))

    torch.testing.assert_close(
        out.cpu(), torch.stack(reference, dim=1), atol=0.025, rtol=0.025
    )
