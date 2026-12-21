"""Qwen text specialization of the vLLM-MUSA cache-out contract."""

import pytest
import torch

pytest.importorskip("torch_musa")
import infini.ops as ops

from tests.utils import get_stream

pytestmark = pytest.mark.skipif(not torch.musa.is_available(), reason="MUSA required")


def _args(batch, inplace):
    torch.manual_seed(827)
    data = torch.randn(batch, 10, 128, device="musa").bfloat16()
    q, k, v = data[:, :8], data[:, 8:9], data[:, 9:]
    qw, kw = torch.randn(2, 128, device="musa").bfloat16().unbind()
    pos = torch.arange(batch, device="musa", dtype=torch.int64) * 417
    phase = torch.randn(8192, 64, device="musa")
    table = torch.cat((phase.cos(), phase.sin()), dim=1).bfloat16()
    slots = torch.tensor(
        [255, -1, 256, 4, 1001, 600, 34, 511, 768, 3, 88, 42, 94, 706, 7, 310][:batch],
        device="musa",
        dtype=torch.int64,
    )
    kc, vc = torch.randn(2, 1024, 128, device="musa").bfloat16().unbind()
    return dict(
        q=q,
        k=k,
        v=v,
        q_weight=qw,
        k_weight=kw,
        positions=pos.expand(3, -1) if inplace else pos.repeat(3, 1),
        cos_sin_cache=table,
        slot_mapping=slots,
        is_neox=True,
        mrope_section_t=64,
        mrope_section_h=0,
        mrope_section_w=0,
        is_interleaved=False,
        eps=1e-6,
        gemma=False,
        q_out=q if inplace else torch.empty_like(q),
        k_out=k if inplace else torch.empty_like(k),
        key_cache=kc,
        value_cache=vc,
    )


@pytest.mark.parametrize("batch", [1, 4, 16])
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("dispatch", [{}, {"implementation_index": 0}])
def test_cache_out(batch, inplace, dispatch):
    stream = get_stream("musa")
    args = _args(batch, inplace)
    q, k, v = [args[name].clone() for name in ("q", "k", "v")]
    q_ref, k_ref = q.clone(), k.clone()
    table = args["cos_sin_cache"]
    kc, vc = [args[name].clone() for name in ("key_cache", "value_cache")]
    ops.fused_qk_rms_norm_rope(
        q_ref,
        k_ref,
        args["q_weight"],
        args["k_weight"],
        args["eps"],
        args["positions"][0],
        table[:, :64],
        table[:, 64:],
        stream=stream,
    )
    scale = torch.ones((), device="musa")
    ops.reshape_and_cache_flash(
        k_ref,
        v,
        args["slot_mapping"],
        scale,
        scale,
        "auto",
        kc.view(4, 256, 1, 128),
        vc.view(4, 256, 1, 128),
        stream=stream,
    )
    ops.fused_qk_rmsnorm_mrope_cache_out(**args, **dispatch, stream=stream)
    if not inplace:
        assert torch.equal(args["q"], q)
        assert torch.equal(args["k"], k)
    assert torch.equal(args["v"], v)
    for name, expected in zip(
        ("q_out", "k_out", "key_cache", "value_cache"), (q_ref, k_ref, kc, vc)
    ):
        assert torch.equal(args[name], expected), name


@pytest.mark.parametrize(
    "field,invalid",
    [
        ("gemma", True),
        ("is_interleaved", True),
        ("is_neox", False),
        ("mrope_section_t", 32),
        ("mrope_section_h", 1),
        ("mrope_section_w", 1),
        ("eps", 0.0),
        ("eps", float("nan")),
        ("positions", lambda t: t[0]),
        ("slot_mapping", lambda t: t.int()),
        ("q_weight", lambda t: t.half()),
        ("key_cache", lambda t: t.t()),
        ("k_out", lambda t: t[..., :64]),
        ("cos_sin_cache", lambda t: t[:, :64]),
    ],
)
@pytest.mark.parametrize("dispatch", [{}, {"implementation_index": 0}])
def test_unsupported_cache_out(field, invalid, dispatch):
    args = _args(4, False)
    args[field] = invalid(args[field]) if callable(invalid) else invalid
    with pytest.raises((ValueError, RuntimeError)):
        ops.fused_qk_rmsnorm_mrope_cache_out(
            **args, **dispatch, stream=get_stream("musa")
        )


def test_cache_out_stream_replay():
    stream = torch.musa.Stream()
    with torch.musa.stream(stream):
        args = _args(4, False)
        raw = get_stream("musa")
        ops.fused_qk_rmsnorm_mrope_cache_out(**args, stream=raw)
        graph = torch.musa.MUSAGraph()
        with torch.musa.graph(graph, stream=stream):
            ops.fused_qk_rmsnorm_mrope_cache_out(**args, stream=raw)
        args["slot_mapping"].copy_(torch.tensor([1, 2, -1, 4], device="musa"))
        args["value_cache"].zero_()
        args["v"].fill_(17)
        args["q"].zero_()
        args["q_out"].fill_(1)
        graph.replay()
        stream.synchronize()
        assert torch.count_nonzero(args["q_out"]).item() == 0
        assert torch.all(args["value_cache"][1:3] == 17)
        assert torch.all(args["value_cache"][3] == 0)
