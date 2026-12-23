import infini.ops
import pytest
import torch

from tests.utils import get_stream


def test_lse_required_when_requested(device):
    if device != "npu":
        pytest.skip("Ascend kernels")

    q = torch.ones(1, 8, 512, device=device, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    with pytest.raises(ValueError, match="supports|SparseAttnSharedkv"):
        infini.ops._deepseek_v4.sparse_attn_sharedkv(
            q,
            *([None] * 13),
            1.0,
            4,
            4,
            3,
            0,
            0,
            128,
            0,
            "TND",
            "PA_ND",
            True,
            out,
            None,
            stream=get_stream(q.device),
        )


def test_decode_without_lse_writes_output(device):
    if device != "npu":
        pytest.skip("Ascend kernels")

    ops = infini.ops._deepseek_v4
    q = torch.zeros((1, 8, 512), dtype=torch.bfloat16, device=device)
    stream = get_stream(q.device)
    offsets = torch.tensor([0, 1], dtype=torch.int32, device=device)
    lengths = torch.tensor([2], dtype=torch.int32, device=device)
    table = torch.tensor([[0]], dtype=torch.int32, device=device)
    empty = torch.empty(0, dtype=torch.int32, device=device)
    metadata = torch.empty(1024, dtype=torch.int32, device=device)
    ops.sparse_attn_sharedkv_metadata(
        offsets,
        empty,
        empty,
        empty,
        lengths,
        8,
        1,
        512,
        1,
        1,
        2,
        0,
        0,
        1,
        4,
        3,
        127,
        0,
        "TND",
        "PA_ND",
        True,
        False,
        metadata,
        stream=stream,
    )
    sinks = torch.zeros(8, dtype=torch.float32, device=device)
    for value in (3.0, -6.0):
        kv = torch.full((1, 32, 1, 512), value, dtype=q.dtype, device=device)
        output = torch.full_like(q, float("nan"))
        ops.sparse_attn_sharedkv(
            q,
            kv,
            None,
            None,
            None,
            table,
            None,
            offsets,
            None,
            None,
            None,
            lengths,
            sinks,
            metadata,
            512**-0.5,
            1,
            4,
            3,
            kv.stride(0),
            0,
            127,
            0,
            "TND",
            "PA_ND",
            False,
            output,
            None,
            stream=stream,
        )
        # Two identical values and a zero-logit attention sink have equal mass.
        torch.testing.assert_close(
            output.cpu(), torch.full_like(q.cpu(), value * 2 / 3)
        )
