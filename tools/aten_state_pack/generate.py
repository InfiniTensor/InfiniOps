"""Generate reviewed grouped state updates from exact mutable ATen list schemas."""
import argparse
import json
from copy import deepcopy
from pathlib import Path
import re
import shutil
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from aten_pack.fixtures import _encode
from aten_pack.generate import read_contract, tensor_case, write_json
from aten_pack.qualify import certify


def catalogue():
    return json.loads((HERE / "states.json").read_text())


def validate(name, row):
    if catalogue().get(name) != row:
        raise ValueError("unknown state projection")
    schema = torch._C.parse_schema(row["schema"])
    if schema.returns or [a.name for a in schema.arguments] != list(row["arguments"]):
        raise ValueError("state schema changed")
    fn = getattr(getattr(torch.ops.aten, schema.name[6:]), schema.overload_name or "default")
    if str(fn._schema) != row["schema"]:
        raise ValueError("reference schema differs")
    for arg, source in zip(schema.arguments, row["arguments"].values()):
        if isinstance(source, str) and source in row["states"] + row["inputs"]:
            if str(arg.type) != "List[Tensor]" or not arg.alias_info or not arg.alias_info.is_write:
                raise ValueError("expected mutable list")
        elif isinstance(source, str) and source not in row["scalars"]:
            raise ValueError("unbound scalar")
    return schema, fn


def cases(row, fn):
    result = []
    rng = torch.Generator().manual_seed(731)
    for i, (shape, strides, attrs) in enumerate(row["tests"]):
        for dtype in [torch.float32, torch.float16, torch.bfloat16, torch.float64]:
            for mixed in ([False, True] if dtype in (torch.float16, torch.bfloat16) else [False]):
                values = {k: v[0] for k, v in row["scalars"].items()}
                values.update(attrs)
                case = dict(name=f"sample_{i}_{str(dtype)[6:]}_{int(mixed)}", attributes=values)
                work, inputs = {}, {}
                for key in row["inputs"] + row["states"]:
                    dt = torch.float32 if mixed and key in row["promotable"] else dtype
                    t = torch.randn(shape, generator=rng, dtype=dt)
                    if key in row["positive_fixture"]:
                        t = t.abs().add_(0.1)
                    inputs[key] = t
                    work[key] = t.to(torch.float64 if dtype == torch.float64 else torch.float32, copy=True)
                args = {}
                for k, v in row["arguments"].items():
                    if not isinstance(v, str):
                        args[k] = v
                    elif v in work:
                        args[k] = [work[v]]
                    elif isinstance(values[v], int):
                        args[k] = [torch.tensor(values[v], dtype=torch.float32)]
                    else:
                        args[k] = values[v]
                fn(**args)
                for key, t in inputs.items():
                    write = key in row["states"]
                    data = tensor_case(_encode(work[key].to(t.dtype) if write else t), write)
                    data["values"] = _encode(t)["values"]
                    if strides:
                        data["strides"] = strides
                        span = 1 + sum((n-1)*stride for n, stride in zip(shape, strides))
                        for field in ("values", "expected"):
                            if field in data:
                                flat = torch.full((span,), -7.0, dtype=t.dtype)
                                source = torch.tensor(data[field], dtype=t.dtype).reshape(shape)
                                flat.as_strided(shape, strides).copy_(source)
                                data[field] = flat.tolist()
                    case[key] = data
                result.append(case)
    for key, (_, lo, _) in row["scalars"].items():
        bad = deepcopy(result[0])
        bad.update(name="invalid_" + key, expect_reject="contract")
        bad["attributes"][key] = lo if key in row["positive"] else lo - 1
        result.append(bad)
    bad = deepcopy(result[0])
    bad.update(name="overlapping_destination", expect_reject="contract")
    t = bad[row["states"][0]]
    t.update(strides=[0], values=[1]*len(t["values"]), expected=[1]*len(t["values"]))
    result.append(bad)
    for sample in result:
        if sample.get("expect_reject"):
            for key in row["states"]:
                sample[key]["expected"] = list(sample[key]["values"])
    return result


def profile(row, sample):
    return tuple(sample[key]["dtype"] for key in row["inputs"] + row["states"])


def lower(name, row, allowed=None):
    op, fn = validate(name, row)
    attrs, guards, steps = [], [], []
    for k, (default, lo, hi) in row["scalars"].items():
        if isinstance(default, int):
            attrs.append(dict(name=k, type="int64_t", default=default))
            steps.append(k)
        else:
            attrs.append(dict(name=k, type="double", default=default, equality="representation"))
            guards.append(f"std::isfinite(v.{k})")
        guards.append(f"v.{k} {'>' if k in row['positive'] else '>='} {lo}")
        if hi is not None:
            guards.append(f"v.{k} < {hi}")
    fields, calls, setup, commit = [], [], [], []
    ref = row["reference"]
    checks = []
    for x, y in row["same_dtype"]:
        guards.append(f"a.{x}.dtype() == a.{y}.dtype()")
    for key in row["inputs"] + row["states"]:
        writable = key in row["states"]
        fields.append({"readwrite" if writable else "read": key})
        if key != ref:
            guards.append(f"a.{key}.shape() == a.{ref}.shape()")
        if key in row["promotable"]:
            guards.append(f"(a.{key}.dtype() == a.{ref}.dtype() || "
                          f"(a.{ref}.dtype() != DataType::kFloat64 && a.{key}.dtype() == DataType::kFloat32))")
        if writable:
            for other in row["states"][:row["states"].index(key)]:
                checks.append(f"if (auto ok = validate_storage(a.{other}, a.{key}, execution, Aliasing::Disjoint); !ok) return ok;")
        else:
            checks.append(f"if (auto ok = validate_storage(a.{key}, a.{ref}, execution, Aliasing::SnapshotInput); !ok) return ok;")
        if writable:
            checks.append(f"if (auto ok = validate_storage(a.{key}, a.{key}, execution, Aliasing::ExactInput); !ok) return ok;")
        setup.append(f"auto dst_{key} = view(a.{key});")
        setup.append(f"auto tmp_{key} = dst_{key}.to(dtype, false, true, at::MemoryFormat::Contiguous);")
        if writable:
            commit.append(f"dst_{key}.copy_(tmp_{key});")
    for source in row["arguments"].values():
        if source == []:
            expr = "c10::List<at::Tensor>()"
        elif source is None:
            expr = "c10::IValue()"
        elif not isinstance(source, str):
            expr = json.dumps(source)
        elif source in steps:
            expr = f"pack(at::full({{}}, v.{source}, dst_{ref}.options().dtype(at::kFloat)))"
        elif source in row["scalars"]:
            expr = "v." + source
        else:
            expr = "pack(tmp_" + source + ")"
        calls.append("stack.emplace_back(" + expr + ");")
    cpp = "".join(x.capitalize() for x in name.split("_"))
    spec = dict(id="infini."+name, version=1, overload="Tensor.state", signature=fields, attributes=attrs,
                dtypes=["float16","bfloat16","float32","float64"],
                rule=dict(header=f"state/{name}.h", symbol=f"infini::ops::rules::state::validate_{name}", version=1),
                semantics="Snapshot state tensors, update on the active device, and write back via " + row["schema"],
                limits="Equal nonempty shapes, nonnegative strides, disjoint state spans. Computation uses float32 unless double. Integer device scalars must be exactly representable in float32.")
    suite = dict(contract=f"infini.{name}@1:Tensor.state", component={"format":"tensor_cases"}, cases=cases(row, fn))
    header = f"""#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>
#include <cmath>
namespace infini::ops::rules::state {{
template<unsigned Version, class A, class V>
Support validate_{name}(const Context &, const A &a, const V &v, bool execution, bool) {{
  using namespace unary_detail;
  std::size_t count;
  if (!element_count(a.{ref}, count) || !count || !({' && '.join(guards)}))
    return Support::No("state shapes, dtypes or scalar domain mismatch");
  {' '.join(checks)}
  return Support::Yes();
}}
}}
"""
    admission = "static Support accepts(const Args &, const Attrs &) { return Support::Yes(); }"
    recheck = ""
    if allowed is not None:
        fields = row["inputs"] + row["states"]
        covered = {profile(row,c) for c in suite["cases"] if not c.get("expect_reject")}
        if not allowed or not allowed <= covered:
            raise ValueError("unknown or empty state dtype coverage")
        types = {"float32":"kFloat32", "float64":"kFloat64", "float16":"kFloat16", "bfloat16":"kBFloat16"}
        conditions = ["(" + " && ".join(
            f"a.{key}.dtype() == DataType::{types[dt]}" for key,dt in zip(fields, combo)) + ")"
            for combo in sorted(allowed)]
        admission = f"""static Support accepts(const Args &a, const Attrs &) {{
    if ({" || ".join(conditions)}) return Support::Yes();
    return Support::No("unqualified state tensor dtype combination");
  }}"""
        recheck = 'if (auto ok = accepts(a,v); !ok) throw std::runtime_error(ok.reason);\n    '
        supported = {dt for combo in allowed for dt in combo}
        excluded = sorted(set(spec["dtypes"]) - supported)
        spec["dtypes"] = [dt for dt in spec["dtypes"] if dt in supported]
        suite["cases"] = [c for c in suite["cases"] if c.get("expect_reject") or profile(row,c) in allowed]
        if excluded:
            suite["rejected_dtypes"] = excluded
            # Exercise the metadata guard even when a device silently narrows storage.
            # Exact sentinels ensure transfers cannot obscure a write before rejection.
            for dtype in excluded:
                bad = deepcopy(suite["cases"][0])
                bad.update(name="unsupported_" + dtype, expect_reject="contract")
                for key in fields:
                    t = bad[key]
                    t.update(dtype=dtype, values=[1] * len(t["values"]))
                    if key in row["states"]:
                        t["expected"] = t["values"][:]
                suite["cases"].append(bad)
    body = f"""struct Impl{cpp} : Kernel<contracts::{cpp}> {{
  {admission}
  static c10::List<at::Tensor> pack(const at::Tensor &t) {{
    c10::List<at::Tensor> list;
    list.push_back(t);
    return list;
  }}
  static void run(const Args &a, const Attrs &v) {{
    {recheck}static const auto op = c10::Dispatcher::singleton().findSchemaOrThrow("{op.name}", "{op.overload_name}");
    const auto dtype = a.{ref}.dtype() == DataType::kFloat64 ? at::kDouble : at::kFloat;
    {' '.join(setup)}
    boxed::Stack stack;
    stack.reserve({len(calls)});
    {' '.join(calls)}
    op.callBoxed(&stack);
    {' '.join(commit)}
  }}
}};
"""
    return spec, suite, header, body, cpp


def dispatch_key(device):
    return {"nvidia": "CUDA", "metax": "CUDA", "hygon": "CUDA", "cpu": "CPU",
            "ascend": "PrivateUse1", "cambricon": "PrivateUse1"}[device]


def generate(out, dispatch, profiles=None):
    version, device = dispatch["torch"], dispatch["device"]
    if not re.fullmatch(r"[A-Za-z0-9_.+-]+", version):
        raise ValueError("invalid SDK version")
    key = dispatch_key(device)
    active, missing, bodies, bind, headers = {}, {}, [], [], []
    for part in ["contracts/functional", "suites/functional", "include/state", "providers"]:
        (out/part).mkdir(parents=True, exist_ok=False)
    for name, row in catalogue().items():
        if key not in dispatch["registrations"].get(row["schema"], []):
            missing[name] = "direct target dispatch absent"
            continue
        spec, suite, header, body, cpp = lower(name, row, None if profiles is None else profiles[name])
        path = out / f"contracts/functional/{name}.json"
        write_json(path, spec)
        read_contract(path)
        write_json(out/f"suites/functional/{name}.json", suite)
        (out/f"include/state/{name}.h").write_text(header)
        headers.append(f"#include <infini/ops/contracts/{name}.h>")
        bodies.append(body)
        bind.append(f"bind<Impl{cpp}, true>(registry);")
        active[name] = row["schema"]
    if active:
        shutil.copy(HERE.parent/"aten_pack/boxed.h", out)
        config = (HERE.parent/"aten_additional/provider-package.cmake").read_text()
        config = config.replace("aten_additional", "aten_state").replace("include/mutation", "include/state")
        config += f"""
file(STRINGS "${{INFINIOPS_ATEN_TORCH}}/version.py" _release REGEX "^__version__")
string(REGEX REPLACE "^[^=]*= *['\\\"]([^'\\\"]+)['\\\"].*$" "\\\\1" _version "${{_release}}")
if(NOT INFINIOPS_ATEN_DEVICE STREQUAL "{device}" OR NOT _version STREQUAL "{version}")
  message(FATAL_ERROR "state package requires {device} and Torch {version}")
endif()
"""
        (out/"provider-package.cmake").write_text(config)
        (out/"providers/state.cc").write_text("\n".join([
            '#include "boxed.h"', '#include <ATen/ops/full.h>', *headers,
            'namespace {', 'using namespace infini::ops;', 'using namespace infini::ops::aten_ops;',
            *bodies, '}', 'struct AtenStateUpdates {',
            '  static void publish(infini::ops::sdk::Registry &registry) {',
            '    using namespace infini::ops::aten_ops;', *bind, '  }', '};',
            'INFINIOPS_IMPLEMENTATION(GROUP, AtenStateUpdates)', '']))
    write_json(out/"manifest.json", dict(generated=active, unavailable=missing, trial=True, torch=version, device=device))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dispatch", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--trial", action="store_true")
    mode.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    generate(args.out, json.loads(args.dispatch.read_text()))
    if args.evidence:
        certify(args.out, json.loads(args.evidence.read_text()))
