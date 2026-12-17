import subprocess
import sys
import textwrap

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
        expected = F.conv1d(window, w, groups=16).transpose(1, 2)
        torch.testing.assert_close(
            y, F.silu(expected) if apply_silu else expected, atol=1e-5, rtol=1e-5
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


# The check that rejects a call whose tensor metadata differs from the one of
# `Make` is an assertion, so the violating call aborts the process: the case
# runs in a child, and the parent reads the exit status and the message.
# `change` is empty for a call that must succeed and selects what the second
# call alters for one that must abort. Only alterations that keep every
# tensor present are cases: without assertions a dropped `final_conv_state`
# reaches the kernel, which then writes through a null pointer and faults
# instead of returning.
_CONV_REUSE_SCRIPT = textwrap.dedent(
    r"""
    import sys

    import infini.ops
    import torch

    change = sys.argv[1]
    torch.manual_seed(7)
    tokens, channels, slots = 64, 256, 4
    qkv = torch.randn(1, tokens, channels, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(channels, 1, 4, device="cuda", dtype=torch.bfloat16) * 0.2
    state = torch.randn(slots, channels, 3, device="cuda", dtype=torch.bfloat16)
    idx = torch.zeros(1, dtype=torch.int32, device="cuda")
    out = torch.empty(1, tokens, channels, device="cuda", dtype=torch.bfloat16)
    final = torch.empty(1, channels, 3, device="cuda", dtype=torch.bfloat16)
    op = infini.ops.CausalConv1d(
        qkv, weight, state, None, None, idx, None, out, final
    )
    if change == "out_shape":
        out = torch.empty(1, 2 * tokens, channels, device="cuda", dtype=torch.bfloat16)
    elif change == "weight_strides":
        wide = torch.randn(channels, 2, 4, device="cuda", dtype=torch.bfloat16)
        weight = wide[:, 0:1, :]
    op(qkv, weight, state, None, None, idx, None, out, final)
    torch.cuda.synchronize()
    """
)


def _conv_reuse_process(change):
    return subprocess.run(
        [sys.executable, "-c", _CONV_REUSE_SCRIPT, change],
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    "change, message",
    (
        ("out_shape", "causal conv metadata changed or nonempty storage is null"),
        ("weight_strides", "causal conv metadata changed or nonempty storage is null"),
    ),
)
def test_conv_rejects_changed_metadata(change, message, device):
    """A call whose tensor metadata differs from `Make` aborts.

    The check is an assertion of the provider. A build without assertions
    cannot show it: the violating call then returns, and the case is skipped.
    """
    if (
        device != "cuda"
        or 0 not in infini.ops.CausalConv1d.active_implementation_indices("cuda")
    ):
        pytest.skip("`CausalConv1d` native is not active")

    accepted = _conv_reuse_process("")
    assert accepted.returncode == 0, accepted.stderr
    rejected = _conv_reuse_process(change)
    if rejected.returncode == 0:
        pytest.skip("the metadata check requires an assertions-enabled build")
    assert message in rejected.stderr
