import infini.ops as ops
import pytest
import torch


def check_output(fn, args, expected):
    out = torch.full_like(expected, 7)
    for _ in range(2):
        fn(*args, out, implementation_index=8)
        torch.testing.assert_close(out, expected)


def test_set_source_view(device):
    source = torch.arange(32, device=device, dtype=torch.float32).reshape(4, 8)
    check_output(ops.set, [torch.zeros_like(source), source], source)
    x = source.new_zeros((2, 2))
    check_output(ops.set, [x, source, 1, [2, 2], [8, 2]], source[:2, 1:5:2])


@pytest.mark.parametrize("dim", [-1, 0, 1])
def test_stack_axis(device, dim):
    x = torch.randn(4, 8, device=device)
    tensors = [x, x + 1]
    check_output(ops.internal_stack, [tensors, dim], torch.stack(tensors, dim))


def test_linear_combination_overwrites_destination(device):
    x = torch.randn(4, 8, device=device)
    a = torch.randn(3, 4, device=device)
    check_output(ops.internal_compute_linear_combination, [x, a],
                 torch.ops.aten._compute_linear_combination(x, a))


def test_narrow_and_add_relu(device):
    x = torch.randn(4, 8, device=device)
    y = torch.randn_like(x)
    check_output(ops.narrow_copy, [x, -1, 2, 3], x[:, 2:5])
    check_output(ops.internal_add_relu, [x, y, 0.5], torch.relu(x + 0.5 * y))


@pytest.mark.parametrize("name", ["slow_conv3d", "slow_conv3d_forward"])
def test_slow_conv3d_out(device, name):
    x = torch.randn(1, 2, 6, 6, 6, device=device)
    w = torch.randn(3, 2, 3, 3, 3, device=device)
    b = torch.randn(3, device=device)
    expected = torch.nn.functional.conv3d(x, w, b)
    check_output(getattr(ops, name), [x, w, b, [3] * 3, [1] * 3, [0] * 3], expected)
