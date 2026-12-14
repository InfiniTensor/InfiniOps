import json
import subprocess
import sys

import infini.ops
import pytest
import torch

from tests.utils import Payload, empty_strided, get_stream, randn_strided


def test_split_alias(device, implementation_index):
    input = torch.arange(12, dtype=torch.float32, device=device).reshape(4, 3)
    expected = input.clone()
    outputs = [input[2:], input[:2]]
    infini.ops.split(
        input,
        2,
        0,
        outputs,
        stream=get_stream(device),
        implementation_index=implementation_index,
    )
    torch.testing.assert_close(outputs[0], expected[:2], rtol=0, atol=0)
    torch.testing.assert_close(outputs[1], expected[2:], rtol=0, atol=0)


@pytest.mark.parametrize("split_size", (2, (2, 2)))
@pytest.mark.parametrize("output_count", (1, 3))
def test_split_rejects_wrong_output_count(
    split_size, output_count, device, implementation_index
):
    input = torch.ones(4, device=device)
    outputs = [torch.empty(2, device=device) for _ in range(output_count)]

    with pytest.raises(ValueError, match="does not support"):
        infini.ops.split(
            input,
            split_size,
            0,
            outputs,
            stream=get_stream(device),
            implementation_index=implementation_index,
        )


def test_split_instance_rejects_changed_output_count(device, implementation_index):
    code = (
        "x = torch.ones(4, device=device)\n"
        "untouched = torch.full((2,), -1.0, device=device)\n"
        "outputs = [untouched.clone(), untouched.clone()]\n"
        "split = infini.ops.Split(x, 2, 0, outputs)\n"
        "split(x, 2, 0, outputs[:1])\n"
        "torch.testing.assert_close(outputs[0], untouched)\n"
    )
    result = _run_split_probe(device, code)

    if result.returncode != 0:
        diagnostic = result.stdout + result.stderr
        assert "output count changed after construction" in diagnostic, diagnostic


def test_split_rejects_output_overlap(device, implementation_index):
    setup = "x = torch.ones((4, 3), device=device)\n"
    probe = setup + (
        "bad = torch.empty((2, 3), dtype=torch.int32, device=device)\n"
        "infini.ops.Split(x, 2, 0, [bad, bad])\n"
    )
    source = (
        setup
        + f"infini.ops.split(x, 2, 0, [x[:2], x[:2]], stream=get_stream(device), implementation_index={implementation_index})\n"
    )
    # Run the constructor probe first so Release builds can skip this check.
    for code, expected_message in (
        (probe, None),
        (source, "Output storage must not overlap"),
    ):
        result = _run_split_probe(device, code)
        diagnostic = result.stdout + result.stderr

        if expected_message is None:
            if result.returncode == 0:
                pytest.skip(
                    "descriptor validation requires an assertions-enabled build"
                )

            assert "assert" in diagnostic.lower(), diagnostic
        else:
            assert result.returncode != 0, "Invalid parameters were accepted"
            assert expected_message in diagnostic, diagnostic


def _run_split_probe(device, code):
    prelude = (
        f"import sys; sys.path[:] = {json.dumps(sys.path)}\n"
        "import infini.ops\nimport torch\n"
        "from tests.utils import get_stream\n"
        f"device = torch.device({str(device)!r})\n"
    )

    return subprocess.run(
        [sys.executable, "-c", prelude + code],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=60,
    )


_TEST_CASES = (
    pytest.param(
        (12,),
        None,
        3,
        0,
        id="one-dimensional-even",
    ),
    pytest.param(
        (10,),
        None,
        4,
        0,
        id="one-dimensional-uneven",
    ),
    pytest.param(
        (4, 12),
        None,
        3,
        1,
        id="two-dimensional",
    ),
    pytest.param(
        (2, 5, 8),
        None,
        3,
        -1,
        id="negative-dimension",
    ),
    pytest.param(
        (4, 6),
        (12, 2),
        2,
        1,
        id="strided-input",
    ),
)


@pytest.mark.auto_act_and_assert
@pytest.mark.parametrize(
    "input_shape, input_strides, split_size, dim",
    _TEST_CASES,
)
@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    (
        (torch.float32, 1e-6, 1e-6),
        (torch.float16, 1e-3, 1e-3),
        (torch.bfloat16, 1e-2, 1e-2),
    ),
)
def test_split(
    input_shape,
    input_strides,
    split_size,
    dim,
    implementation_index,
    dtype,
    device,
    rtol,
    atol,
):
    input = randn_strided(input_shape, input_strides, dtype=dtype, device=device)
    output_shapes = tuple(
        output.shape for output in torch.split(input, split_size, dim=dim)
    )
    outs = [
        empty_strided(shape, None, dtype=dtype, device=device)
        for shape in output_shapes
    ]

    return Payload(
        lambda *args: _split(
            *args,
            split_size=split_size,
            dim=dim,
            implementation_index=implementation_index,
        ),
        lambda *args: _torch_split(
            *args,
            split_size=split_size,
            dim=dim,
        ),
        (input, outs),
        {},
        rtol=rtol,
        atol=atol,
    )


def _split(input, outs, *, split_size, dim, implementation_index):
    infini.ops.split(
        input,
        split_size,
        dim,
        outs,
        stream=get_stream(input.device),
        implementation_index=implementation_index,
    )

    return torch.cat(outs, dim=dim)


def _torch_split(input, outs, *, split_size, dim):
    for out, expected in zip(outs, torch.split(input, split_size, dim=dim)):
        out.copy_(expected)

    return torch.cat(outs, dim=dim)


def test_split_zero_split_size_on_empty_axis(device, implementation_index):
    input = torch.empty((2, 0, 3), device=device)
    (expected,) = input.split(0, dim=1)
    out = torch.empty_like(expected)

    infini.ops.split(
        input,
        0,
        1,
        [out],
        implementation_index=implementation_index,
        stream=get_stream(device),
    )

    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize("sizes", ((1, 0, 3), (0, 4), ()))
@pytest.mark.parametrize("dim", (0, -1))
def test_split_with_sizes(sizes, dim, device, implementation_index):
    shape = (sum(sizes), 3) if dim == 0 else (3, sum(sizes))
    input = torch.arange(shape[0] * shape[1], dtype=torch.float32, device=device)
    input = input.reshape(shape)
    expected = torch.split(input, sizes, dim)
    outputs = [torch.empty_like(part) for part in expected]

    infini.ops.split(
        input,
        list(sizes),
        dim,
        outputs,
        implementation_index=implementation_index,
        stream=get_stream(device),
    )

    for output, part in zip(outputs, expected, strict=True):
        torch.testing.assert_close(output, part)


def test_split_with_sizes_preserves_aliased_input(device, implementation_index):
    input = torch.arange(5, dtype=torch.float32, device=device)
    expected = [part.clone() for part in input.split([2, 3])]
    outputs = [input[3:], input[:3]]

    infini.ops.split(
        input,
        [2, 3],
        0,
        outputs,
        implementation_index=implementation_index,
        stream=get_stream(device),
    )

    for output, part in zip(outputs, expected, strict=True):
        torch.testing.assert_close(output, part)
