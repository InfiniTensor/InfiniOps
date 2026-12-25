"""Exercise the opt-in 310P C++ entry points, not raw AscendC launchers."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sysconfig

import pytest
import torch


@pytest.fixture(scope="session")
def sdk():
    prefix = os.environ.get("INFINIOPS_310P_TEST_PREFIX")
    if not prefix:
        pytest.skip("set INFINIOPS_310P_TEST_PREFIX to the 310P installation")
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    prefix = Path(prefix).resolve()
    return prefix


@pytest.fixture
def decode(bridge):
    return bridge


# Graph replay and malformed cache views need private C++ state.
@pytest.fixture(scope="session")
def bridge(tmp_path_factory, sdk):
    prefix = sdk
    root = Path(torch.__file__).parent
    module = "_test_310p"
    build = tmp_path_factory.mktemp("ascend310p")
    output = build / (module + sysconfig.get_config_var("EXT_SUFFIX"))
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-shared",
            "-fPIC",
            f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
            f"-I{sysconfig.get_path('include')}",
            f"-I{root}/include",
            f"-I{prefix}/include",
            f"-I{os.environ.get('ASCEND_HOME_PATH', '/usr/local/Ascend/ascend-toolkit/latest')}/include",
            str(Path(__file__).with_name("ascend_graph_bridge.cc")),
            f"-L{prefix}/lib",
            f"-L{root}/lib",
            f"-Wl,-rpath,{prefix}/lib",
            "-linfiniops",
            "-linfinirt",
            "-ltorch_python",
            "-ltorch_cpu",
            "-lc10",
            "-o",
            str(output),
        ],
        check=True,
    )
    spec = importlib.util.spec_from_file_location(module, output)
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    mapped = Path("/proc/self/maps").read_text()
    assert any(
        str(prefix / name) in mapped
        for name in ("lib/libinfiniops.so", "libinfiniops.so")
    )
    return api


@pytest.fixture
def small(bridge):
    bridge.plan(1)
    try:
        yield bridge
    finally:
        bridge.plan(0)


@pytest.fixture
def graph_stream(small):
    torch.npu.synchronize()
    with torch.npu.stream(torch.npu.Stream()):
        try:
            yield small
        finally:
            torch.npu.synchronize()


def sample(*shape):
    return torch.randn(*shape).half().npu()


def compressed_inputs():
    phase = torch.zeros(16, 1, 32)
    phase[..., 16:] = 1
    return (
        sample(16, 40, 96),
        sample(16, 256),
        sample(16, 32),
        torch.zeros(16, 256, 288).half().npu(),
        torch.zeros(16, dtype=torch.int32).npu(),
        phase.npu(),
        sample(40, 64, 256) * 0,
        sample(40, 256, 64) * 0.01,
    )


def pack(weight):
    import torch_npu

    return torch_npu.npu_format_cast(weight.contiguous().npu(), 29)


@pytest.mark.parametrize("kind", ["short", "cpu", "float", "stride", "weight"])
def test_invalid_residual(decode, kind):
    x, r, w = sample(1, 2560), sample(1, 2560), sample(2560)
    if kind == "short":
        r = r[:, :1]
    elif kind == "cpu":
        r = r.cpu()
    elif kind == "float":
        r = r.float()
    elif kind == "stride":
        r = sample(1, 5120)[:, ::2]
    else:
        w = w[:-1]
    with pytest.raises(RuntimeError, match="residual"):
        decode.decode_add_rms_norm(x, r, w)


@pytest.mark.parametrize("scale", [0, 1, 512])
def test_residual_precision(decode, scale):
    import torch_npu

    x, r, w = sample(1, 2560) * scale, sample(1, 2560) * scale, sample(2560)
    y, new = decode.decode_add_rms_norm(x, r, w)
    ref, _, expected = torch_npu.npu_add_rms_norm(x, r, w, epsilon=1e-5)
    torch.testing.assert_close(new.cpu(), expected.cpu(), atol=0, rtol=0)
    torch.testing.assert_close(y.cpu(), ref.cpu(), atol=1e-4, rtol=0.002)


@pytest.mark.parametrize("batch", [1, 4, 16])
@pytest.mark.parametrize("immutable", [False, True])
def test_linear_graph_rebind_input(graph_stream, batch, immutable, tmp_path):
    ops = graph_stream
    x = sample(batch, 2560)
    w = sample(1056, 2560) * 0.01
    y = sample(batch, 1056)
    ops.plan(1 if batch < 16 else 2)
    path = tmp_path / "weight.fp16"
    if immutable:
        w.cpu().numpy().tofile(path)
    graph = ops.linear_graph(x, w, y, str(path) if immutable else "")
    for step in range(2):
        if step and not immutable:
            w.zero_()
        x.copy_(sample(batch, 2560))
        graph.replay()
        expected = torch.nn.functional.linear(x.cpu().float(), w.cpu().float())
        torch.testing.assert_close(y.cpu(), expected.half(), atol=0.003, rtol=0.003)


def test_graph_weight_reuse(graph_stream):
    ops = graph_stream
    x = sample(4, 2560)
    raw = sample(12800, 2560) * 0.01
    w = pack(raw)
    for scale in (1, 0):
        if not scale:
            w.zero_()
        expected = (x.cpu().float() @ raw.cpu().float().T).half() * scale
        results = ops.capture_weights(x, w)
        assert len(results) == 4
        for y, batch in zip(results, [1, 4, 1, 4]):
            torch.testing.assert_close(
                y.cpu(), expected[:batch], rtol=0.003, atol=0.003
            )


def test_slot_error_recovery(graph_stream):
    ops = graph_stream
    ops.plan(2)
    args = compressed_inputs()
    index = args[4]
    mask = torch.zeros(16, 1, 1, 256).half().npu()
    out, graph = ops.compressed_custom(*args, args[5][..., 16:], mask, True)

    def run():
        graph.replay()

    run()
    expected = out.cpu()
    index.fill_(256)
    with pytest.raises(RuntimeError, match="MLA slot"):
        run()
    assert not index.cpu().count_nonzero()
    args[3].zero_()
    run()
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(args[3].cpu()[:, 0, :256], args[1].cpu(), rtol=0, atol=0)


@pytest.mark.parametrize("slot", [-1, 256, 0, 255])
def test_compressed_slots(small, slot):
    small.plan(2)
    lat = sample(16, 256)
    cache = torch.zeros(16, 256, 288).half().npu()
    index = torch.full((16,), slot, dtype=torch.int32).npu()
    phase = torch.zeros(16, 1, 32).npu()
    args = (
        sample(16, 40, 96),
        lat,
        sample(16, 32),
        cache,
        index,
        phase,
        sample(40, 64, 256),
        sample(40, 256, 64),
    )
    if slot < 0 or slot >= 256:
        with pytest.raises(RuntimeError, match="MLA slot"):
            small.compressed(*args)
        assert not cache.cpu().count_nonzero()
    else:
        small.compressed(*args)
        torch.testing.assert_close(
            cache.cpu()[:, slot, :256], lat.cpu(), rtol=0, atol=0
        )


@pytest.mark.parametrize("slot", [-1, 384])
def test_paged_slots(small, slot):
    index = torch.tensor([slot], dtype=torch.int32).npu()
    with pytest.raises(RuntimeError, match="MLA slot"):
        small.paged_bad(
            sample(1, 40, 96),
            sample(1, 256),
            sample(1, 32),
            index,
            torch.zeros(1, 1, 32).npu(),
            pack(sample(5120, 256)),
            0,
        )


@pytest.mark.parametrize("bad", ["index_type", "cache_size", "phase"])
def test_compressed_contract(small, bad):
    small.plan(2)
    cache = torch.zeros(16, 255 if bad == "cache_size" else 256, 288).half().npu()
    index = torch.zeros(
        16, dtype=torch.int64 if bad == "index_type" else torch.int32
    ).npu()
    phase = torch.zeros(16, 1, 16 if bad == "phase" else 32).npu()
    with pytest.raises(RuntimeError, match="compressed|rotary"):
        small.compressed(
            sample(16, 40, 96),
            sample(16, 256),
            sample(16, 32),
            cache,
            index,
            phase,
            sample(40, 64, 256),
            sample(40, 256, 64),
        )


@pytest.mark.parametrize("overlap", [1, 2], ids=["same", "partial"])
def test_paged_overlap(small, overlap):
    index = torch.zeros(1, dtype=torch.int32).npu()
    with pytest.raises(RuntimeError, match="separate storage"):
        small.paged_bad(
            sample(1, 40, 96),
            sample(1, 256),
            sample(1, 32),
            index,
            torch.zeros(1, 1, 32).npu(),
            pack(sample(5120, 256)),
            overlap,
        )


@pytest.mark.parametrize("kind", ["independent", "offset", "stride", "dtype"])
def test_rotary_layout(small, kind):
    small.plan(2)
    args = compressed_inputs()
    phase = args[5]
    sine = {
        "independent": phase[..., 16:].clone(),
        "offset": phase[..., 15:31],
        "stride": phase[..., ::2],
        "dtype": phase[..., 16:].half(),
    }[kind]
    with pytest.raises(RuntimeError, match="rotary"):
        small.compressed_custom(
            *args, sine, torch.zeros(16, 1, 1, 256).half().npu(), False
        )
    assert not args[3].cpu().count_nonzero()


def test_rotated_key_and_query(small):
    small.plan(2)
    args = compressed_inputs()
    q, lat, pe, cache, _, _, _, wv = args
    out = small.compressed(*args)
    key = torch.cat((-pe.cpu()[:, 16:], pe.cpu()[:, :16]), -1)
    torch.testing.assert_close(cache.cpu()[:, 0, 256:], key, rtol=0, atol=0)
    query = torch.cat((-q.cpu()[..., 80:], q.cpu()[..., 64:80]), -1)
    score = (query.float() * key[:, None].float()).sum(-1) / (96**0.5)
    prob = score.exp() / (score.exp() + 255)
    z = (prob[..., None] * lat.cpu()[:, None].float()).half()
    ref = torch.einsum("bhk,hkd->bhd", z.float(), wv.cpu().float())
    torch.testing.assert_close(
        out.cpu(), ref.reshape(16, -1).half(), rtol=0.01, atol=0.00005
    )


def test_bridge_compressed_mla(bridge):
    args = compressed_inputs()
    q, latent, pe, cache, slots, phase, wk, wv = args
    other = torch.zeros_like(cache)
    mask = torch.zeros(16, 1, 1, 256).half().npu()
    bridge.plan(2)
    try:
        ref = bridge.compressed(*args)
    finally:
        bridge.plan(0)
    op = bridge.compressed_mla_decode
    out = op(q, latent, pe, other, slots, phase, mask, wk, wv)
    torch.testing.assert_close(out.cpu(), ref.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(other.cpu(), cache.cpu(), rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="rotary phase"):
        op(q, latent, pe, other, slots, phase[..., :16], mask, wk, wv)


@pytest.mark.parametrize("batch", [1, 4])
def test_joint_projection(decode, batch):
    x = sample(batch, 2560)
    w = sample(1056, 2560) * 0.01
    qa, ka = sample(768), sample(256)
    packed = pack(w)
    raw = decode.decode_linear(x, packed)
    torch.testing.assert_close(
        raw.cpu(), (x.cpu().float() @ w.cpu().float().T).half(), rtol=0.003, atol=0.003
    )
    actual = decode.joint_mla_projection(x, packed, qa, ka)
    q, k, pe = raw.cpu().split([768, 256, 32], dim=1)
    for part, weight, result in zip((q, k), (qa, ka), actual[:2]):
        z = part.float()
        ref = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-6)
        torch.testing.assert_close(
            result.cpu(), (ref * weight.cpu()).half(), rtol=0.003, atol=1e-4
        )
    torch.testing.assert_close(actual[2].cpu(), pe, rtol=0, atol=0)


@pytest.mark.parametrize("width", [256, 768, 1025])
def test_joint_rejects_unsplittable_layout(decode, width):
    with pytest.raises(RuntimeError, match="joint input"):
        decode.joint_mla_projection(
            sample(4, width), pack(sample(1056, width)), sample(768), sample(256)
        )


@pytest.mark.parametrize("q_len,k_len", [(767, 256), (768, 255)])
def test_short_norm(decode, q_len, k_len):
    with pytest.raises(RuntimeError, match="norm"):
        decode.joint_mla_projection(
            sample(1, 2560), pack(sample(1056, 2560)), sample(q_len), sample(k_len)
        )


@pytest.mark.parametrize("kind", ["short", "dtype", "device", "rank"])
def test_invalid_projection(decode, kind):
    x = sample(1, 256)
    if kind == "short":
        x = x[:, :128]
    elif kind == "dtype":
        x = x.float()
    elif kind == "device":
        x = x.cpu()
    else:
        x = x.flatten()
    with pytest.raises(RuntimeError, match="projection"):
        decode.decode_linear(x, pack(sample(512, 256)))


@pytest.mark.parametrize("batch", [1, 4])
def test_attention_padding(decode, batch):
    x = sample(batch, 40, 96)
    w = pack(sample(2560, 2560))
    y = decode.decode_linear(x, w)
    dense = x[:, :, :64].contiguous().view(batch, 2560)
    torch.testing.assert_close(
        y.cpu(), decode.decode_linear(dense, w).cpu(), atol=0, rtol=0
    )


@pytest.mark.parametrize("batch", [1, 4])
def test_full_vocab(decode, batch):
    w = torch.zeros(73448, 2560, dtype=torch.float16)
    w[:, 0] = -2
    w[-1, 0] = -1
    y = decode.decode_linear(torch.ones(batch, 2560).half().npu(), pack(w))
    assert y.shape == (batch, 73448)
    assert y.cpu().argmax(1).tolist() == [73447] * batch


def test_fallback_and_plan_switch(small):
    x = sample(1, 768)
    w = pack(sample(12800, 768))
    y = small.project(x, w)
    small.plan(0)
    torch.testing.assert_close(y.cpu(), small.project(x, w).cpu(), atol=0, rtol=0)


def test_weight_reuse(decode):
    x, w = sample(4, 2560), pack(sample(12800, 2560))
    first = decode.decode_linear(x[:1], w)
    torch.testing.assert_close(
        decode.decode_linear(x, w)[:1].cpu(), first.cpu(), rtol=0.002, atol=0.002
    )
    w.zero_()
    assert not decode.decode_linear(x[:1], w).cpu().count_nonzero()


@pytest.mark.parametrize("batch", [1, 4])
def test_strided_fallback(decode, batch):
    x = sample(batch, 512)[:, ::2]
    w = sample(512, 256)
    got = decode.decode_linear(x, pack(w))
    ref = x.cpu().float() @ w.cpu().float().T
    torch.testing.assert_close(got.cpu(), ref.half(), rtol=0.003, atol=0.02)


@pytest.mark.parametrize("batch", [1, 4])
def test_bridge_decode_ops(bridge, batch):
    ops = bridge
    x = sample(batch, 2560)
    residual = sample(batch, 2560)
    norm = sample(2560)
    joint = pack(sample(1056, 2560) * 0.01)
    q_norm, k_norm = sample(768), sample(256)
    linear = pack(sample(512, 256) * 0.01)
    dense = sample(batch, 256)
    bridge.plan(1)
    try:
        expected = bridge.project(dense, linear)
        parts = bridge.joint(x, joint, q_norm, k_norm)
        pair = bridge.residual(x, residual, norm)
    finally:
        bridge.plan(0)
    got = ops.decode_linear(dense, linear)
    torch.testing.assert_close(got.cpu(), expected.cpu(), rtol=0, atol=0)
    actual = ops.joint_mla_projection(x, joint, q_norm, k_norm)
    assert len(actual) == len(parts) == 3
    for result, ref in zip(actual, parts):
        torch.testing.assert_close(result.cpu(), ref.cpu(), rtol=0, atol=0)
    for result, ref in zip(ops.decode_add_rms_norm(x, residual, norm), pair):
        torch.testing.assert_close(result.cpu(), ref.cpu(), rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="joint input"):
        ops.joint_mla_projection(dense, joint, q_norm, k_norm)
    # The standard plan rejects padded input. A leaked small-batch plan accepts it.
    with pytest.raises(RuntimeError, match="unexpected paged attention"):
        bridge.project(sample(batch, 40, 96), pack(sample(2560, 2560)))
