"""Dense-independent layout oracles for canonical tensor cases."""
import copy
import torch

from aten_pack.fixtures import _encode
from aten_pack.generate import tensor_case


def sample(label, inputs, attrs, outputs):
    case = dict(name=label, attributes=attrs)
    for tensors, write in ((inputs, False), (outputs, True)):
        for key, value in tensors.items():
            case[key] = tensor_case(_encode(value.contiguous()), write, set())
    return case


def sparse_case(op, dtype, duplicate=False):
    right = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=dtype)
    indices = torch.tensor([[0, 0, 1, 3], [0, 1, 1, 0]])
    values = torch.tensor([1, 2, -3, 4], dtype=dtype)
    if duplicate:
        indices = torch.cat((indices[:, 2:], indices[:, :3]), dim=1)
        values = torch.cat((values[2:], values[:3]))
    lhs = torch.zeros(4, 2, dtype=dtype)
    for (i, j), x in zip(indices.t(), values):
        lhs[i, j] += x
    product = lhs @ right
    active = torch.tensor([0, 1, 3])
    inputs = dict(indices=indices, values=values, right=right)
    attrs = dict(rows=4)
    if op == "sparse_hybrid_mm":
        outputs = dict(out_indices=active[None], out_values=product[active])
    elif op == "sparse_addmm":
        base = torch.tensor([[0, 2], [1, 0]])
        v = torch.tensor([1, -1], dtype=dtype)
        inputs.update(base_indices=base, base_values=v)
        attrs.update(alpha=1.5, beta=-2.)
        extra = torch.stack((active.repeat_interleave(3), torch.arange(3).repeat(3)))
        outputs = dict(out_indices=torch.cat((base, extra), dim=1),
                       out_values=torch.cat((-2 * v, 1.5 * product[active].flatten())))
    elif op == "sparse_sampled_addmm":
        offsets = torch.tensor([0, 2, 2, 3, 4])
        columns = torch.tensor([0, 2, 1, 2])
        v = torch.tensor([-2, 0, 4, 1], dtype=dtype)
        inputs = dict(offsets=offsets, columns=columns, values=v, lhs=lhs, right=right)
        attrs = dict(alpha=1.5, beta=-2.)
        result = -2 * v + 1.5 * product[[0, 0, 2, 3], columns]
        outputs = dict(out_offsets=offsets, out_columns=columns, out_values=result)
    else:
        raise ValueError(op)
    return sample("duplicate_rows" if duplicate else str(dtype).split(".")[-1], inputs, attrs, outputs)


def tiled_case(op, dtype, h, w):
    # Exercise multiple row and column tiles as well as asymmetric grids.
    k = h if dtype == torch.bfloat16 else 2 * h
    n = 2 * w if dtype == torch.float16 else 3 * w
    x = ((torch.arange(k * n).view(k, n) % 31) - 15).to(dtype)
    grid = torch.stack([torch.stack([x[i:i+h, j:j+w] for i in range(0, k, h)])
                        for j in range(0, n, w)])
    label = str(dtype).split(".")[-1]
    if op == "pack_matrix_tiles":
        return sample(label, dict(input=x), dict(block_rows=h, block_columns=w), dict(out=grid))
    lhs = ((torch.arange(k * 3).reshape(3, k) % 3) - 1).to(dtype)
    return sample(label, dict(lhs=lhs, right=grid), {}, dict(out=(lhs.double() @ x.double()).to(dtype)))


def rejection(source, writes, name):
    case = copy.deepcopy(source)
    case.update(name=name, expect_reject="contract")
    for key in writes:
        case[key]["expected"] = case[key]["values"][:]
    return case


def fixtures(op, inputs, writes):
    if op.startswith("sparse_"):
        cases = [sparse_case(op, dtype) for dtype in (torch.float32, torch.float64)]
        cases.append(sparse_case(op, torch.float32, duplicate=True))
    else:
        cases = [tiled_case(op, dtype, 16, 16) for dtype in (torch.float16, torch.bfloat16)]
        cases.append(tiled_case(op, torch.float32, 2, 3))
    source = cases[0]
    overlap = rejection(source, writes, "overlapping_destination")
    dst = overlap[writes[-1]]
    dst["strides"] = [0] * len(dst["shape"])
    bad = rejection(source, writes, "mismatched_metadata")
    if op == "pack_matrix_tiles":
        bad["attributes"]["block_columns"] = 0
    elif op == "matmul_tiled_rhs":
        grid = bad["right"]["shape"]
        grid[:2] = [1, grid[0] * grid[1]]
    elif op == "sparse_sampled_addmm":
        bad["offsets"]["shape"] = [1, 5]
    else:
        bad["attributes"]["rows"] = -1
    wrong = rejection(source, writes, "wrong_dtype")
    wrong[inputs[0]]["dtype"] = "float32"
    return cases + [overlap, bad, wrong]
