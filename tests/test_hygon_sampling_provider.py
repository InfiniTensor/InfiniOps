"""Opt-in checks for the standalone HCU provider (see providers/hygon_sampling)."""

import ctypes as c
import os

import pytest
import torch

LIB = os.getenv("INFINI_HCU_SAMPLING_LIBRARY")
pytestmark = pytest.mark.skipif(
    not LIB, reason="Hygon sampling provider not configured"
)


class Row(c.Structure):
    _fields_ = [
        ("index", c.c_int64),
        ("temperature", c.c_float),
        ("p", c.c_float),
        ("k", c.c_int),
        ("u", c.c_float),
    ]


def invoke(x, rows, n):
    fn = c.CDLL(LIB).infiniops_hcu_sample_v1
    fn.restype = c.c_char_p
    fn.argtypes = [
        c.c_int,
        c.c_void_p,
        c.c_int,
        c.c_void_p,
        c.c_int64,
        c.c_int,
        c.c_int,
        c.POINTER(Row),
        c.c_void_p,
        c.c_int,
        c.c_void_p,
        c.c_void_p,
    ]
    b = len(rows)
    ids = torch.empty(b, dtype=torch.long, device=x.device)
    scores = torch.empty((b, 3 + n), dtype=torch.float32)
    top = torch.empty((b, n), dtype=torch.int32)
    err = fn(
        x.device.index,
        torch.cuda.current_stream().cuda_stream,
        [torch.float32, torch.float16, torch.bfloat16].index(x.dtype),
        x.data_ptr(),
        *x.shape,
        b,
        (Row * b)(*rows),
        ids.data_ptr(),
        n,
        scores.data_ptr() if n else None,
        top.data_ptr() if n else None,
    )
    assert not err, err
    return ids.cpu(), scores, top


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("unbounded", [True, False])
def test_sampling(dtype, unbounded):
    # Packed prompt tails, reordered rows, nucleus truncation and greedy.
    rows = [
        Row(3, 0.0, 1, 7, 0.4),
        Row(0, 0.78, 0.77, 12, 0.6),
        Row(2, 1.25, 1, -1 if unbounded else 3, 0.25),
        Row(1, 1, 0.000001, 10, 0.87),
        Row(2, 1, 0, 2, 0.999),
        Row(4, 1, 1, 1, 0),
    ]
    x = torch.randn((5, 151936), generator=torch.Generator().manual_seed(97)).to(dtype)
    # Keep the top positions distinct even in BF16.
    x[:, :32] = torch.linspace(9, 5, 32)
    with torch.cuda.stream(torch.cuda.Stream()):
        logits = x.cuda()
        ids, scores, top = invoke(logits, rows, 10)
        assert torch.equal(ids, invoke(logits, rows, 0)[0])
    for j, r in enumerate(rows):
        greedy = not r.temperature or not r.p or r.k == 1
        expected = (x[r.index].double() / (1 if greedy else r.temperature)).log_softmax(
            0
        )
        vals, indices = expected.sort(descending=True, stable=True)
        k = 1 if greedy else r.k if r.k > 0 else x.shape[1]
        dist = vals[:k].softmax(0)
        support = k if r.p == 1 else min(k, 1 + int((dist.cumsum(0) < r.p).sum()))
        probs = vals[:support].softmax(0)
        pos = int((probs.cumsum(0) <= r.u).sum())
        assert ids[j] == indices[pos]
        assert int(scores[j, 2]) == support
        torch.testing.assert_close(
            scores[j, :2].double(),
            torch.stack([vals[pos], probs[pos].log()]),
            atol=2e-5,
            rtol=0,
        )
        assert torch.equal(top[j], indices[:10])
        torch.testing.assert_close(scores[j, 3:].double(), vals[:10], atol=2e-5, rtol=0)


def test_greedy_ties():
    ids, _, top = invoke(
        torch.zeros((1, 16), device="cuda"), [Row(0, 0, 1, 1, 0.5)], 16
    )
    assert ids.item() == 0 and top[0, 0] == 0
    assert len(set(top.flatten().tolist())) == 16
