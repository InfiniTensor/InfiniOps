from tests.contract_checks import check_in_child
import infini.ops
import pytest
import torch
import torch.nn.functional as F

from tests.utils import get_stream

if not hasattr(infini.ops, "MoeDecodeDense"):
    pytest.skip(
        "`MoeDecodeDense` is not available on this platform", allow_module_level=True
    )


@pytest.mark.parametrize(
    "h,i,topk",
    [(256, 256, 2), (256, 512, 2), (2048, 256, 9), (128, 256, 2), (256, 128, 2)],
)
@pytest.mark.parametrize("offset", [0, 1])
def test_moe_decode_dense(request, h, i, topk, device, implementation_index, offset):
    x, w13, w2 = (
        (torch.randn(2, h, device=device) * 0.2).bfloat16(),
        (torch.randn(topk, 2 * i, h, device=device) * 0.2).bfloat16(),
        (torch.randn(topk, h, i, device=device) * 0.2).bfloat16(),
    )
    w = torch.tensor([[0.3, 0.7], [0.8, 0.2]], dtype=torch.float32, device=device)
    idx = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32, device=device)
    if topk == 9:
        routes = torch.arange(topk, dtype=torch.int32, device=device)
        idx = torch.stack((routes, routes.flip(0)))
        w = torch.softmax(torch.randn(2, topk, device=device), dim=1)
    out = torch.empty_like(x)
    workspace = torch.empty(
        2 * topk * i * x.element_size(), device=device, dtype=torch.uint8
    )
    if offset:
        x, w13, w2 = [F.pad(a.flatten(), (1, 0))[1:].view_as(a) for a in (x, w13, w2)]
    if h % 256 or i % 256:
        if device != "cuda":
            pytest.skip("alignment restriction is specific to the NVIDIA backend")
        if check_in_child(request, "256"):
            infini.ops.moe_decode_dense(
                x,
                w13,
                w2,
                w,
                idx,
                out,
                workspace=workspace,
                stream=get_stream(device),
                implementation_index=implementation_index,
            )
        return

    args = (x, w13, w2, w, idx, out)
    op = infini.ops.MoeDecodeDense(*args) if offset else None

    def run():
        if op is not None:
            op(*args, workspace=workspace, stream=get_stream(device))
        else:
            infini.ops.moe_decode_dense(
                *args,
                workspace=workspace,
                stream=get_stream(device),
                implementation_index=implementation_index,
            )

    run()
    if device == "cuda" and torch.version.cuda:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        out.fill_(float("nan"))
        graph.replay()

    gate, up = torch.einsum("th,tkih->tki", x.float(), w13[idx].float()).chunk(2, -1)
    # Both projections round to BF16 before the activation and route reduction.
    expected = (F.silu(gate.bfloat16().float()) * up.bfloat16().float()).bfloat16()
    experts = torch.einsum(
        "tki,tkhi->tkh", expected.float(), w2[idx].float()
    ).bfloat16()
    torch.testing.assert_close(
        out.float(),
        (experts.float() * w[..., None]).sum(1).bfloat16().float(),
        rtol=0.02,
        atol=0.003,
    )


def test_moe_decode_rejects_oversized_topk_before_launch(
    request, device, implementation_index
):
    h = 256
    x = torch.zeros((1, h), device=device, dtype=torch.bfloat16)
    workspace = torch.ones(33 * h * x.element_size(), device=device, dtype=torch.uint8)
    if check_in_child(request, "topk"):
        infini.ops.moe_decode_dense(
            x,
            x.new_zeros((33, 2 * h, h)),
            x.new_zeros((33, h, h)),
            torch.ones((1, 33), device=device),
            torch.zeros((1, 33), device=device, dtype=torch.int32),
            torch.empty_like(x),
            workspace=workspace,
            stream=get_stream(device),
            implementation_index=implementation_index,
        )


def test_decode_workspace_too_small(device, implementation_index):
    x = torch.ones(1, 256, device=device, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="contract violated"):
        infini.ops.moe_decode_dense(
            x,
            x.new_ones((1, 512, 256)),
            x.new_ones((1, 256, 256)),
            torch.ones((1, 1), device=device),
            torch.zeros((1, 1), device=device, dtype=torch.int32),
            torch.empty_like(x),
            workspace=torch.empty(510, dtype=torch.uint8, device=device),
            stream=get_stream(device),
            implementation_index=implementation_index,
        )


@pytest.mark.parametrize("alias", range(6))
def test_moe_decode_dense_workspace_overlap(device, alias):
    if device != "cuda":
        pytest.skip("NVIDIA workspace contract")
    storage = torch.empty(4096, dtype=torch.uint8, device=device)
    x = torch.empty(2, 256, dtype=torch.bfloat16, device=device)
    args = [
        x,
        x.new_empty(2, 512, 256),
        x.new_empty(2, 256, 256),
        x.new_zeros(2, 2, dtype=torch.float32),
        x.new_zeros(2, 2, dtype=torch.int32),
        torch.empty_like(x),
    ]
    tensor = args[alias]
    # Exercise partial overlap in both directions with aligned pointers.
    if tensor.nbytes >= 2048:
        workspace = tensor.view(torch.uint8).flatten()[256:2304]
    else:
        args[alias] = (
            storage[256 : 256 + tensor.nbytes].view(tensor.dtype).view_as(tensor)
        )
        workspace = storage[:2048]
    with pytest.raises(ValueError, match="alias"):
        infini.ops.moe_decode_dense(
            *args, workspace=workspace, stream=get_stream(device)
        )


@pytest.mark.parametrize("change", ["tokens", "topk", "dtype", "stride", "output"])
def test_decode_instance_metadata(device, change):
    if device != "cuda":
        pytest.skip("NVIDIA instance contract")

    def inputs(tokens=1, topk=1):
        x = torch.zeros((tokens, 256), dtype=torch.bfloat16, device=device)
        return [
            x,
            x.new_zeros((2, 512, 256)),
            x.new_zeros((2, 256, 256)),
            torch.ones((tokens, topk), dtype=torch.float32, device=device),
            torch.zeros((tokens, topk), dtype=torch.int32, device=device),
            torch.full_like(x, 1),
        ]

    original = inputs()
    op = infini.ops.MoeDecodeDense(*original)
    # Keep backing storage large enough even if a regression bypasses the check.
    storage = torch.empty(1024, dtype=torch.uint8, device=device)
    kwargs = dict(workspace=storage[:512], stream=get_stream(device))
    args = inputs()
    op(*args, **kwargs)
    torch.testing.assert_close(args[-1], torch.zeros_like(args[-1]))

    if change == "tokens":
        args = inputs(tokens=2)
    elif change == "topk":
        args = inputs(topk=2)
    elif change == "dtype":
        args[4] = args[4].long()
    elif change == "stride":
        args[2] = args[2].transpose(1, 2)
    else:
        args[-1] = args[-1].view(2, 128)
    with pytest.raises(ValueError, match="contract violated"):
        op(*args, **kwargs)
