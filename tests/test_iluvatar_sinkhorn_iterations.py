import infini.ops
import pytest
import torch

from tests.utils import cuda_family_platform, get_stream

pytestmark = pytest.mark.iluvatar


@pytest.mark.parametrize(
    "n,rounds,eps", [(1, 1, 1e-6), (63, 2, 0.01), (64, 20, 1e-6), (65, 20, 1e-6)]
)
def test_sinkhorn_iterations(device, n, rounds, eps):
    op = getattr(infini.ops, "SinkhornIterations", None)
    if device != "cuda" or op is None or cuda_family_platform(op) != "iluvatar":
        pytest.skip("requires SinkhornIterations on Iluvatar")

    rng = torch.Generator().manual_seed(1234)
    logits = torch.randn(n, 4, 4, generator=rng, dtype=torch.float32).to(device)
    x = logits.softmax(-1) + eps
    before = x.clone()
    expected = x.clone()
    expected /= expected.sum(1, True) + eps
    for _ in range(1, rounds):
        expected /= expected.sum(2, True) + eps
        expected /= expected.sum(1, True) + eps

    out = torch.empty_like(x)
    infini.ops.sinkhorn_iterations(out, x, eps, rounds, stream=get_stream(device))
    assert torch.equal(x.view(torch.int32), before.view(torch.int32))
    assert torch.equal(out.view(torch.int32), expected.view(torch.int32))
    with pytest.raises((ValueError, RuntimeError)):
        infini.ops.sinkhorn_iterations(x, x, eps, rounds, stream=get_stream(device))
