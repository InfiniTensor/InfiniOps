import infini.ops
import pytest

import torch
from tests.utils import get_stream


@pytest.mark.parametrize("mix_dtype", (torch.float32, torch.bfloat16))
def test_mhc_pre_from_mix_and_post(device, mix_dtype):
    if device != "mlu" or not hasattr(
        getattr(infini.ops, "_deepseek_v4", None), "mhc_pre_from_mix"
    ):
        pytest.skip("requires the Cambricon DeepSeek V4 MHC operators")
    batch, seq, hidden = 2, 17, 4096
    eps, sinkhorn_eps, post_mult, iterations = 1e-6, 1e-5, 1.75, 20
    residual = torch.randn(batch, seq, 4, hidden, dtype=torch.bfloat16)
    raw = torch.randn(batch, seq, 24, dtype=residual.dtype)
    base = torch.randn(24)
    scales = torch.rand(3)
    x = torch.randn(batch, seq, hidden, dtype=residual.dtype)
    scaled = torch.empty_like(raw, device=device)
    collapsed = torch.empty_like(x, device=device)
    post = torch.empty(batch, seq, 4, 1, dtype=mix_dtype, device=device)
    matrix = torch.empty(batch, seq, 4, 4, dtype=mix_dtype, device=device)
    residual_mlu = residual.to(device)
    stream = get_stream(scaled.device)
    infini.ops._deepseek_v4.mhc_rms_scale(
        residual_mlu, raw.to(device), eps, scaled, stream=stream
    )
    infini.ops._deepseek_v4.mhc_pre_from_mix(
        residual_mlu,
        scaled,
        scales.to(device),
        base.to(device),
        eps,
        sinkhorn_eps,
        post_mult,
        iterations,
        post,
        matrix,
        collapsed,
        stream=stream,
    )

    inv_rms = (residual.float().square().mean(dim=(-1, -2)) + eps).rsqrt()
    scaled_ref = (raw.float() * inv_rms[..., None]).bfloat16()
    torch.testing.assert_close(scaled.cpu(), scaled_ref, atol=0.008, rtol=0.008)
    mixes = scaled_ref.float()
    pre_ref = (mixes[..., :4] * scales[0] + base[:4]).sigmoid() + eps
    post_ref = ((mixes[..., 4:8] * scales[1] + base[4:8]).sigmoid() * post_mult).to(
        mix_dtype
    )
    mix = mixes[..., 8:] * scales[2] + base[8:]
    matrix_ref = mix.reshape(batch, seq, 4, 4).softmax(-1) + sinkhorn_eps
    matrix_ref /= matrix_ref.sum(-2, keepdim=True) + sinkhorn_eps
    for _ in range(iterations - 1):
        matrix_ref /= matrix_ref.sum(-1, keepdim=True) + sinkhorn_eps
        matrix_ref /= matrix_ref.sum(-2, keepdim=True) + sinkhorn_eps
    matrix_ref = matrix_ref.to(mix_dtype)
    collapsed_ref = (residual.float() * pre_ref[..., None]).sum(-2).bfloat16()
    torch.testing.assert_close(post.cpu().squeeze(-1), post_ref, atol=0.008, rtol=0.008)
    torch.testing.assert_close(matrix.cpu(), matrix_ref, atol=0.008, rtol=0.008)
    torch.testing.assert_close(collapsed.cpu(), collapsed_ref, atol=0.015, rtol=0.015)

    result = torch.empty_like(residual, device=device)
    infini.ops.mhc_post(x.to(device), residual_mlu, post, matrix, result, stream=stream)
    mixed = torch.einsum("bsij,bsid->bsjd", matrix_ref.float(), residual.float())
    expected = mixed + x.float().unsqueeze(2) * post_ref.float().unsqueeze(-1)
    torch.testing.assert_close(result.cpu(), expected.bfloat16(), atol=0.025, rtol=0.02)
