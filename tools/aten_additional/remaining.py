"""Supplemental dense out variants with data guards and empty result support."""
import torch

from aten_pack import fixtures
from aten_pack.generate import lower as functional


def _log_sigmoid_without_cache(x):
    return torch.nn.functional.logsigmoid(x), x.new_empty((0,))


# Only reviewed auxiliary results may differ across SDKs. The flag selects
# the fixture oracle, never a different kernel or a relaxed output check.
EMPTY_RESULT_REFERENCES = {"log_sigmoid_forward.out1": _log_sigmoid_without_cache}


def catalogue(*, empty_outputs=()):
    if set(empty_outputs) - EMPTY_RESULT_REFERENCES.keys():
        raise ValueError("unreviewed auxiliary result")
    oracles = {key.rsplit(".", 1)[0]: EMPTY_RESULT_REFERENCES[key] for key in empty_outputs}
    x = torch.tensor([1., 2.])
    u = torch.ones_like(x)
    samples = {
        "gather": ("gather", [torch.arange(6.).view(2, 3), -1,
                              torch.tensor([[2, 1, 2, 0]])], {}),
        "histogram": ("histogram.bin_ct", [x, 2], {"range": [0., 3.]}),
        "histogram_edges": ("histogram.bins_tensor", [x, torch.tensor([0., 1.5, 3.])], {}),
        "add_relu": ("_add_relu.Tensor", [-x, u], {"alpha": 1.5}),
        "linalg_lstsq": ("linalg_lstsq", [torch.eye(2), x[:, None]], {"driver": "gels"}),
        "log_sigmoid_forward": ("log_sigmoid_forward", [x], {}),
        "batch_norm_update_functional": ("_batch_norm_with_update_functional",
            [torch.arange(18.).reshape(1, 2, 3, 3), u, u, u, u, .2, 1e-5], {}),
        "coo_rows_to_offsets": ("_convert_indices_from_coo_to_csr", [torch.tensor([0, 0, 2]), 3], {}),
        "offsets_to_coo": ("_convert_indices_from_csr_to_coo",
            [torch.tensor([0, 2, 2, 3]), torch.tensor([0, 2, 1])], {}),
    }
    result = {}
    for name, (target, args, kwargs) in samples.items():
        symbol, _, variant = target.partition(".")
        try:
            schema = getattr(getattr(torch.ops.aten, symbol), variant or "default")._schema
        except AttributeError:
            result[name] = {"schema": None}
            continue
        oracle = oracles.get(name)
        result[name] = dict(schema=str(schema), sample=(fixtures._encode([args, kwargs]), None), oracle=oracle)
    return result


def lower(name, row):
    op = torch._C.parse_schema(row["schema"])
    spec, suite, header, emit, cpp = functional(
        name, op, row["sample"], reference=row["oracle"], accept_empty=len(op.returns) > 1, defer_body=True)
    spec["rule"]["header"] = f"mutation/{name}.h"
    header = header.replace("<aten_pack/dense.h>", "<mutation/dense.h>")
    guard = {
        "gather": "indices::along_axis(s.at(0).toTensor(), s.at(1).toInt(), s.at(2).toTensor()); ",
        "_convert_indices_from_coo_to_csr": "indices::sorted_in_range(s.at(0).toTensor(), s.at(1).toInt()); ",
        "_convert_indices_from_csr_to_coo": "indices::segments(s.at(0).toTensor(), s.at(1).toTensor()); ",
    }.get(op.name.removeprefix("aten::"), "")
    if op.name == "aten::gather":
        spec["limits"] += (" Equal-rank non-scalar input and int64 indices. The index shape "
                           "determines the result. Checking the index range synchronizes a predicate.")
        for dtype in (torch.float16, torch.bfloat16):
            args = [torch.tensor([[2., 4.], [6., 8.]], dtype=dtype),
                    0, torch.tensor([[1, 0], [1, 1]])]
            extra = functional(name, op, (fixtures._encode([args, {}]), None), defer_body=True)
            case = extra[1]["cases"][0]
            case["name"] = "repeated_rows_" + str(dtype).split(".")[-1]
            suite["cases"].append(case)
            spec["dtypes"] = sorted(set(spec["dtypes"]) | set(extra[0]["dtypes"]))
    elif guard:
        spec["limits"] += (" Nonempty int64 vectors with int32-representable indices. "
                           "Ordered rows or valid segment offsets required. "
                           "Data validation synchronizes predicate scalars before execution.")
    return spec, suite, header, emit(guard), cpp


INDEX_RECIPES = frozenset({"gather"})
