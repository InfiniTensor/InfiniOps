"""Generate the optional ATen routing package and independent tensor cases."""
from pathlib import Path
import argparse
import copy
import json
import math
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from aten_pack.identity import bind_target
from generate_contracts import read_contract
from aten_pack.qualify import certify


FLOAT = ["float16", "bfloat16", "float32"]
INT = ["int32", "int64"]


def tensor(shape, values, dtype="int32", *, output=False):
    assert math.prod(shape) == len(values)
    result = dict(shape=list(shape), dtype=dtype, values=list(values))
    if output:
        result.update(expected=list(values), values=[0]*len(values))
        if dtype in FLOAT:
            result["atol"] = 0.0001
    return result


def dst(shape, values, dtype="int32"):
    return tensor(shape, values, dtype, output=True)


def reject(case, name, **changes):
    bad = copy.deepcopy(case)
    bad.update(name=name, expect_reject="contract", **changes)
    for value in bad.values():
        if isinstance(value, dict) and "expected" in value:
            value["expected"] = list(value["values"])
    return bad


def sum_cases():
    for dt in FLOAT:
        x = tensor((2, 2, 2), range(1, 9), dt)
        ids = tensor((2, 2), [1, -1, 0, 7])
        base = dict(name="mapped_"+dt, attributes={}, values=x, ids=ids,
                    mapping=tensor((2,), [-1, 3]), out=dst((2, 2), [1, 2, 0, 0], dt))
        yield base
        yield dict(base, name="masked_"+dt, mapping=None, out=dst((2, 2), [1, 2, 12, 14], dt))
        yield dict(base, name="plain_"+dt, mapping=None, ids=None, out=dst((2, 2), [4, 6, 12, 14], dt))
        # Require the small residual to survive cancellation in low precision.
        values = [v for v in (-4096, 2**-6, -8192, 4096, 8192) for _ in range(4)]
        yield dict(base, name="cancellation_"+dt, values=tensor((1, 5, 4), values, dt),
                   ids=None, mapping=None, out=dst((1, 4), [2**-6]*4, dt))
    yield dict(base, name="wide_indices", ids=tensor((2, 2), [0, 1, 0, 0], "int64"),
               mapping=tensor((2,), [0, -1], "int64"), out=dst((2, 2), [1, 2, 12, 14], dt))
    yield reject(base, "map_without_ids", ids=None)
    yield reject(base, "bad_type", ids=tensor((2, 2), [1]*4, "float32"))
    yield reject(base, "wrong_output", out=dst((4,), [0]*4, dt))


def sample_cases():
    for dt in FLOAT:
        for i, (u, p, k, temp, expected) in enumerate([
                (0., 1., 4, 1., 1), (.85, 1., 4, 1., 3), (.85, .5, 4, 1., 1),
                (.95, 1., 2, 1., 3), (.99, 1., 1, 1., 1), (.99, 1., 4, 0., 1),
                (.99, 0., 4, 1., 1), (.99, 1., 8, 1., 2)]):
            attrs = dict(uniform=u, top_p=p, top_k=k, temperature=temp)
            case = dict(name=f"draw_{dt}_{i}", attributes=attrs, logits=tensor((4,), [1, 3, 0, 2], dt),
                        out=dst((), [expected]))
            yield case
        yield dict(case, name="first_tied_max_"+dt, logits=tensor((3,), [0, 2, 2], dt),
                   attributes=dict(attrs, top_k=1), out=dst((1,), [1], "int64"))
        for width in (513, 2049):
            values = [-5] * width
            values[width - 2:] = [-1, -1]
            yield dict(case, name=f"negative_tie_{dt}_{width}", logits=tensor((width,), values, dt),
                       attributes=dict(attrs, top_k=1), out=dst((), [width - 2]))
    for key, value in (("uniform", -1.), ("top_k", 0), ("temperature", -1.), ("top_p", 2.)):
        yield reject(case, "bad_"+key, attributes=dict(attrs, **{key: value}))


def plan_cases():
    # Each group has a unique source token here. In-group ordering is not contractual.
    for gated in (False, True):
        for transpose in (False, True):
            attrs = dict(groups=4, width=3, depth=5, gated=gated, transpose=transpose, alignment=4)
            first, second = [], []
            for count in (1, 1, 1, 0):
                for result, n, k in ((first, 6 if gated else 3, 5), (second, 5, 3)):
                    result.extend([n, count, k] if transpose else [count, n, k])
            case = dict(name=f"plan_{int(gated)}_{int(transpose)}", attributes=attrs,
                        ids=tensor((2, 2), [2, -1, 0, 1]), offsets=dst((5,), [0, 1, 2, 3, 3]),
                        first=dst((4, 3), first), second=dst((4, 3), second),
                        gather=dst((4,), [1, 1, 0, -1]), scatter=dst((4,), [2, 3, 0, 1]),
                        aligned=None if transpose else dst((5,), [0, 4, 8, 12, 12]))
            yield case
    yield dict(case, name="wide_route_ids", ids=tensor((2, 2), [2, -1, 0, 1], "int64"))
    yield reject(case, "bad_groups", attributes=dict(attrs, groups=0))
    yield reject(case, "bad_alignment", attributes=dict(attrs, alignment=0), aligned=dst((5,), [0]*5))


def quant_cases():
    for dt in FLOAT:
        for bits in (4, 8):
            for affine in (False, True):
                mid = 1 << (bits-1)
                def pack(a, b):
                    return [a | (b << 4)] if bits == 4 else [a, b]
                q = pack(mid+1, mid+2) + pack(mid-1, mid)
                attrs = dict(routes=2, block_rows=2, bits=bits)
                zeros = tensor((1, bits//4, 1), pack(mid, mid+1), "uint8") if affine else None
                weights = tensor((1, 2), [.5, 1.], "float32") if affine else None
                values = [2.5, -2., 5., -4.] if affine else [5., -1., 5., -1.]
                case = dict(name=f"packed_{dt}_{bits}_{int(affine)}", attributes=attrs,
                            input=tensor((1, 2), [1, 2], dt), packed=tensor((1, 2, bits//4), q, "uint8"),
                            scales=tensor((1, 2, 1), [1, 1], dt), zeros=zeros, weights=weights,
                            order=tensor((2,), [1, 0]), groups=tensor((1,), [0]), count=tensor((1,), [2]),
                            out=dst((1, 2, 2), values, dt))
                yield case
    yield dict(case, name="wide_route_table", order=tensor((2,), [1, 0], "int64"),
               groups=tensor((1,), [0], "int64"), count=tensor((1,), [2], "int64"))
    yield dict(case, name="nonlocal_group", groups=tensor((1,), [-1]), out=dst((1, 2, 2), [0]*4, dt))
    yield reject(case, "bad_bits", attributes=dict(attrs, bits=3))
    yield reject(case, "bad_tile", attributes=dict(attrs, block_rows=0))


def definitions():
    yield ("routed_sum", "Sum the route axis, excluding negative and non-local IDs.",
           "values ids? mapping?", "out", {}, FLOAT+INT, sum_cases)
    yield ("sample_from_uniform", "Select by inverse CDF of sorted finite logits, using an external draw. "
           "Clip the CDF mass at min(top_p, CDF[top_k-1]). Zero temperature, draw or mass selects argmax.",
           "logits", "out", dict(uniform=0., top_p=1., top_k=1, temperature=1.), FLOAT+INT, sample_cases)
    yield ("grouped_matmul_plan", "Build two GEMM shape tables and mutually inverse route maps. "
           "Negative-one IDs use the valid-count sentinel. Within-group ordering is unspecified.",
           "ids", "offsets first second gather scatter aligned?",
           dict(groups=1, width=1, depth=1, gated=True, transpose=False, alignment=1), INT, plan_cases)
    yield ("routed_quantized_linear", "Sum block-routed products with low-nibble-first packed weights. "
           "A negative group or padded route contributes zero. Scales partition the reduction dimension.",
           "input packed scales zeros? weights? order groups count", "out",
           dict(routes=1, block_rows=1, bits=4), FLOAT+INT+["uint8"], quant_cases)


def generate(root, target):
    device, version = target["device"], target["torch"]
    if not all(isinstance(v, str) and v.strip() for v in (device, version)):
        raise ValueError("the target device and SDK version must be specified")
    manifest = dict(device=device, torch=version, trial=True, generated={}, unavailable={})
    for part in ("providers", "include/routing", "contracts/functional", "suites/functional"):
        (root/part).mkdir(parents=True, exist_ok=False)
    if device == "nvidia":
        shutil.copytree(HERE/"cuda", root/"cuda")
    shutil.copy(HERE/"routing.cc", root/"providers")
    shutil.copy(HERE/"rules.h", root/"include/routing")
    shutil.copy(HERE.parent/"aten_pack/dense.h", root/"include/routing")
    shutil.copy(HERE/"provider-package.cmake", root)
    bind_target(root, device, version)
    for name, description, reads, writes, defaults, dtypes, cases in definitions():
        signature = []
        for mode, names in (("read", reads), ("write", writes)):
            for key in names.split():
                entry = {mode: key.rstrip("?")}
                if key.endswith("?"):
                    entry["optional"] = True
                signature.append(entry)
        attrs = []
        for key, value in defaults.items():
            typ = {int: "int64_t", bool: "bool", float: "double"}[type(value)]
            attrs.append(dict(name=key, default=value, type=typ))
            if typ == "double":
                attrs[-1]["equality"] = "representation"
        spec = dict(id="infini."+name, version=1, overload="Tensor.out", signature=signature,
                    attributes=attrs, dtypes=dtypes, semantics=description,
                    limits="Nonempty contiguous buffers, disjoint writes. Requires all component ATen kernels.",
                    rule=dict(version=1, header="routing/rules.h", symbol="infini::ops::rules::routing::validate_"+name))
        path = root/"contracts/functional"/(name+".json")
        path.write_text(json.dumps(spec, indent=2)+"\n")
        read_contract(path)
        manifest["generated"][name] = spec["id"]+"@1:Tensor.out"
        suite = dict(component=dict(format="tensor_cases"), contract=spec["id"]+"@1:Tensor.out", cases=list(cases()))
        (root/"suites/functional"/path.name).write_text(json.dumps(suite, indent=2)+"\n")
    (root/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dispatch", type=Path, required=True,
                        help="target inventory from aten_pack/probe.py")
    parser.add_argument("--evidence", type=Path,
                        help="require full qualification of this identical trial package")
    args = parser.parse_args()
    generate(args.output, json.loads(args.dispatch.read_text()))
    if args.evidence:
        certify(args.output, json.loads(args.evidence.read_text()))
