import infini.ops
import pytest
import torch
import torch.nn.functional as F

from tests.utils import get_stream

if not hasattr(infini.ops, "CausalConv1d"):
    pytest.skip("CausalConv1d is unavailable", allow_module_level=True)


@pytest.mark.parametrize("length", [1, 17])
@pytest.mark.smoke
@pytest.mark.parametrize("apply_silu", [False, True])
def test_causal_conv1d(device, implementation_index, length, apply_silu):
    x = torch.randn((2, length, 16), device=device)
    w = torch.randn((16, 1, 4), device=device)
    state = torch.randn((2, 16, 3), device=device)
    final = torch.empty_like(state)
    y = torch.empty_like(x)

    def run():
        infini.ops.causal_conv1d(
            x,
            w,
            state,
            None,
            None,
            None,
            None,
            y,
            final,
            stream=get_stream(device),
            implementation_index=implementation_index,
            **({"apply_silu": True} if apply_silu else {}),
        )

    def check():
        window = torch.cat((state, x.transpose(1, 2)), dim=-1)
        # NPU conv1d may use reduced precision for float32. Use a full
        # precision oracle with the original tolerance on Ascend.
        if device == "npu":
            expected = F.conv1d(window.cpu(), w.cpu(), groups=16).transpose(1, 2)
        else:
            expected = F.conv1d(window, w, groups=16).transpose(1, 2)
        torch.testing.assert_close(
            y.cpu() if device == "npu" else y,
            F.silu(expected) if apply_silu else expected,
            atol=1e-5, rtol=1e-5,
        )
        torch.testing.assert_close(final, window[:, :, -3:])

    run()
    check()
    if device == "cuda" and torch.version.cuda:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        x.neg_()
        graph.replay()
        check()


@pytest.mark.parametrize("length,apply_silu", [(1, True), (3, True), (17, False)])
def test_ascend_native_conv_slots(device, implementation_index, length, apply_silu):
    if device != "npu":
        pytest.skip("Requires Ascend")
    rng = torch.Generator().manual_seed(17)
    x = torch.randn(2, length, 1024, generator=rng).bfloat16()
    w = torch.randn(1024, 1, 4, generator=rng).bfloat16()
    pool = torch.randn(3, 1024, 3, generator=rng).bfloat16()
    window = torch.cat([pool[:2], x.transpose(1, 2)], dim=2)
    ref = F.conv1d(window.float(), w.float(), groups=1024).transpose(1, 2)
    if apply_silu:
        ref = F.silu(ref)
    src = torch.tensor([0, 1], dtype=torch.int32, device=device)
    dst = torch.tensor([1, 0], dtype=torch.int32, device=device)
    for slot in (implementation_index, None):
        state = pool.to(device)
        out = torch.empty_like(x, device=device)
        infini.ops.causal_conv1d(
            x.to(device), w.to(device), state, None, None, src, dst, out, None,
            stream=get_stream(device), implementation_index=slot, apply_silu=apply_silu,
        )
        torch.testing.assert_close(out.cpu().float(), ref, atol=0.01, rtol=0.01)
        actual = state.cpu()
        torch.testing.assert_close(actual[[1, 0]], window[:, :, -3:], rtol=0, atol=0)
        torch.testing.assert_close(actual[2], pool[2], rtol=0, atol=0)


@pytest.mark.parametrize("width", [1024, 2048])
@pytest.mark.parametrize("offsets", [[0, 1, 2], [0, 3, 8]])
@pytest.mark.parametrize("index_type", [torch.int32, torch.int64])
def test_ascend_native_conv_packed(device, implementation_index, offsets, index_type, width):
    if device != "npu":
        pytest.skip("Requires Ascend")
    rng = torch.Generator().manual_seed(42)
    x = torch.randn(1, offsets[-1], width, generator=rng).bfloat16()
    weight = torch.randn(width, 1, 4, generator=rng).bfloat16()
    pool = torch.randn(5, width, 3, generator=rng).bfloat16()
    src = torch.tensor([2, 1], dtype=index_type)
    dst = torch.tensor([3, 4], dtype=index_type)
    seq = torch.tensor(offsets, dtype=index_type)
    inputs = [t.to(device) for t in (x, weight, pool, seq, src, dst)]
    out = torch.empty_like(inputs[0])
    torch.npu.synchronize()
    infini.ops.causal_conv1d(
        *inputs[:3], None, *inputs[3:], out, None, apply_silu=True,
        stream=get_stream(device), implementation_index=implementation_index,
    )
    actual = inputs[2].cpu()
    torch.testing.assert_close(actual[:3], pool[:3], rtol=0, atol=0)
    for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
        window = torch.cat([pool[src[i]][None], x[:, start:end].transpose(1, 2)], dim=2)
        ref = F.silu(F.conv1d(window.float(), weight.float(), groups=width))
        torch.testing.assert_close(out.cpu()[:, start:end].float(), ref.transpose(1, 2),
                                   rtol=0.01, atol=0.01)
        torch.testing.assert_close(actual[dst[i]], window[0, :, -3:], rtol=0, atol=0)


@pytest.mark.parametrize("index_type", [torch.int32, torch.int64])
def test_ascend_single_decode_slots(device, implementation_index, index_type):
    if device != "npu":
        pytest.skip("Requires Ascend")
    rng = torch.Generator().manual_seed(87)
    x = torch.randn(1, 1, 2048, generator=rng).bfloat16()
    w = torch.randn(2048, 1, 4, generator=rng).bfloat16()
    pool = torch.randn(4, 2048, 3, generator=rng).bfloat16()
    state = pool.to(device)
    out = torch.empty_like(x, device=device)
    seq = torch.tensor([0, 1], device=device, dtype=index_type)
    for src, dst in [(2, 3), (3, 3), (3, 1)]:
        window = torch.cat((pool[src], x[0].T), dim=1)
        expected = F.silu((window.float() * w[:, 0].float()).sum(-1))
        pool[dst] = window[:, 1:]
        infini.ops.causal_conv1d(
            x.to(device), w.to(device), state, None, seq,
            torch.tensor([src], device=device, dtype=index_type),
            torch.tensor([dst], device=device, dtype=index_type),
            out, None, stream=get_stream(device), apply_silu=True,
            implementation_index=implementation_index,
        )
        torch.testing.assert_close(out.cpu().flatten(), expected.bfloat16())
        torch.testing.assert_close(state.cpu(), pool, atol=0, rtol=0)
