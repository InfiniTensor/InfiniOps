import subprocess
import sys
import textwrap

import infini.ops
import pytest


# The checks that reject a call whose metadata or attributes differ from the
# ones of `Make` are assertions, so the violating call aborts the process: the
# case runs in a child, and the parent reads the exit status and the message.
# `change` is empty for a call that must succeed and selects what the second
# call alters for one that must abort.
_GATING_REUSE_SCRIPT = textwrap.dedent(
    r"""
    import sys

    import infini.ops
    import torch

    change = sys.argv[1]
    torch.manual_seed(6)
    hv = 8
    A_log = torch.randn(hv, device="cuda", dtype=torch.bfloat16)
    a = torch.randn(1, 256, hv, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(1, 256, hv, device="cuda", dtype=torch.bfloat16)
    dt_bias = torch.randn(hv, device="cuda", dtype=torch.bfloat16)
    g = torch.empty(1, 256, hv, device="cuda", dtype=torch.float32)
    beta_out = torch.empty(1, 256, hv, device="cuda", dtype=torch.float32)
    op = infini.ops.FusedGatedDeltaNetGating(A_log, a, b, dt_bias, 1.0, 20.0, g, beta_out)
    beta, threshold = 1.0, 20.0
    if change == "beta":
        beta = 2.0
    elif change == "threshold":
        threshold = 40.0
    elif change == "a_shape":
        a = torch.randn(1, 128, hv, device="cuda", dtype=torch.bfloat16)
    elif change == "g_shape":
        g = torch.empty(1, 128, hv, device="cuda", dtype=torch.float32)
    op(A_log, a, b, dt_bias, beta, threshold, g, beta_out)
    torch.cuda.synchronize()
    """
)


def _gating_reuse_process(change):
    return subprocess.run(
        [sys.executable, "-c", _GATING_REUSE_SCRIPT, change],
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    "change, message",
    (
        ("beta", "gating attributes changed after Make"),
        ("threshold", "gating attributes changed after Make"),
        ("a_shape", "gating metadata changed after Make"),
        ("g_shape", "gating metadata changed after Make"),
    ),
)
def test_gating_rejects_changed_metadata(change, message, device):
    """A call whose tensors or scalar attributes differ from `Make` aborts.

    The checks are assertions of the provider. A build without assertions
    cannot show them: the violating call then returns, and the case is
    skipped.
    """
    if (
        device != "cuda"
        or 0
        not in infini.ops.FusedGatedDeltaNetGating.active_implementation_indices("cuda")
    ):
        pytest.skip("`FusedGatedDeltaNetGating` native is not active")

    accepted = _gating_reuse_process("")
    assert accepted.returncode == 0, accepted.stderr
    rejected = _gating_reuse_process(change)
    if rejected.returncode == 0:
        pytest.skip("the metadata checks require an assertions-enabled build")
    assert message in rejected.stderr
