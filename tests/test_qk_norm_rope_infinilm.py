import infini.ops
import pytest
import torch

from tests.utils import get_stream


@pytest.mark.parametrize("tokens", [1, 4, 8, 16, 32])
@pytest.mark.parametrize("inplace", [True, False])
def test_qk_norm_rope_infinilm(tokens, inplace, device, implementation_index):
    if torch.device(device).type != "musa":
        pytest.skip("Moore decode specialization")
    rng = torch.Generator().manual_seed(3357 + tokens)

    def bf16(*shape):
        return torch.randn(*shape, generator=rng).bfloat16().to(device)

    query = bf16(tokens, 8, 512)
    key = bf16(tokens, 1536)[:, 1024:]
    weight = bf16(512)
    positions = torch.arange(tokens, device=device) * 3 + 1
    cache = torch.randn(tokens * 3, 64, generator=rng).to(device)
    stream = get_stream(query.device)
    q_ref = query.clone()
    k_ref = torch.empty(key.shape, device=device, dtype=key.dtype)
    infini.ops._deepseek_v4.rms_norm_self(q_ref, 1e-6, q_ref, stream=stream)
    infini.ops.rms_norm(key, weight, 1e-6, k_ref, stream=stream)
    infini.ops.rotary_embedding(
        positions, q_ref, k_ref, cache, 512, False, 448, False, stream=stream
    )
    q_out = query if inplace else torch.empty_like(query)
    k_out = torch.empty(key.shape, device=device, dtype=key.dtype)
    infini.ops._deepseek_v4.qk_norm_rope_infinilm(
        query,
        key,
        weight,
        positions,
        cache,
        1e-6,
        q_out,
        k_out,
        stream=stream,
        implementation_index=implementation_index,
    )
    torch.testing.assert_close(q_out, q_ref, atol=0, rtol=0)
    torch.testing.assert_close(k_out, k_ref, atol=0, rtol=0)
