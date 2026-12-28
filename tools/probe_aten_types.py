"""Probe optional typed ATen overloads against the checked-in suite goldens.

Plan creation and verification need only the source tree. Only 'run' imports
Torch. Run it on an idle accelerator with the intended SDK and visibility mask.
A passing probe selects a candidate for the full native runner, never a default.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def plan(root, device, watch=lambda path: None):
    from dtype_variants import additional_cases
    from generate_contracts import read_contract
    from generate_suites import read_suite

    folder = root / "providers/common/aten/operators"
    bindings = json.loads((folder / "typed_bindings.json").read_text())
    blocked = {"uint16", "uint32", "uint64"}
    if device in ("cambricon", "ascend"):
        blocked.add("float64")
    items = []
    for key, binding in sorted(bindings.items()):
        spec = read_contract(root / "contracts" / (key + ".json"))
        if not blocked.intersection(spec["dtypes"]) or " | " in binding["schema"]:
            continue
        path = root / "suites" / (key + ".json")
        watch(path)
        suite = read_suite(path)
        cases = suite["cases"] + suite.get("session_cases", [])
        shared = suite.get("shared_cases", [])
        variants = additional_cases(spec, cases, shared_cases=shared)
        slots = [t["name"] for t in spec["tensors"]]
        for case in cases + shared + variants:
            if case.get("expect_reject"):
                continue
            types = [case[k].get("dtype", "float32") for k in slots]
            if not blocked.intersection(types):
                continue
            items.append(dict(key=key, slots=slots, types=types, case=case, binding=binding,
                              defaults={a["name"]: a.get("default") for a in spec["attributes"]}))
    return dict(device=device, probe=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), items=items)


def execute(torch, dev, item, *, precision=False):
    case = item["case"]
    args = {**item["defaults"], **case.get("attributes", {})}
    op = item["binding"]["schema"].split("(")[0]
    symbol, _, overload = op.partition(".")
    if dev.type in ("npu", "mlu") and not torch._C._dispatch_has_kernel_for_dispatch_key(
            "aten::" + op, "PrivateUse1"):
        raise ValueError("missing direct PrivateUse1 registration")
    fn = getattr(getattr(torch.ops.aten, symbol), overload or "default")
    memory, references = {}, {}
    outputs = []
    for slot, dtype in zip(item["slots"], item["types"]):
        t = case[slot]
        host = torch.tensor(t["values"], dtype=getattr(torch, dtype))
        if precision and dtype == "float64" and "expected" not in t:
            # A backend can pass small exact goldens by computing in FP32.
            # Force a low mantissa bit and compare with a CPU double oracle.
            host += torch.arange(1, host.numel() + 1, dtype=host.dtype) * (2.0 ** -37)
        if not host.numel() or not all(t["shape"]):
            raise ValueError("empty view cannot prove dtype support")
        # Byte transfers keep the high bits observable even on SDKs where
        # native dtype copies silently narrow. Include canaries on both sides.
        raw = torch.nn.functional.pad(host.view(torch.uint8), (32, 32), value=165)
        data = raw.to(dev)
        base = data[32:-32].view(host.dtype)
        view = (base.as_strided(t["shape"], t["strides"]) if "strides" in t
                else base[:math.prod(t["shape"])].reshape(t["shape"]))
        if view.dtype != host.dtype or view.data_ptr() != data.data_ptr() + 32:
            raise ValueError("incompatible storage projection")
        references[view.data_ptr()] = host.as_strided(view.shape, view.stride())
        args[slot] = view
        memory[slot] = (raw, data, host.dtype)
        if "expected" in t:
            outputs.append(slot)
    if len(outputs) != 1:
        raise ValueError("requires one caller-owned destination")
    out = args[outputs[0]]
    args.update(false=False, true=True, one=1, zero=0, output_type=out.dtype, grad_type=out.dtype,
                approximation="tanh" if args.get("tanh_approximation") else "none")
    if "alpha" in args:
        args["typed_alpha"] = args["alpha"] if out.is_floating_point() else int(args["alpha"])
    if item["key"] == "conversion/cast" and args["input"].shape != out.shape:
        args["input"] = args["input"].view(out.shape)
    inputs, kwargs = [], {}
    tokens = item["binding"]["arguments"].split()
    if len(tokens) != len(fn._schema.arguments):
        raise ValueError("schema arity mismatch")
    for slot, token in zip(fn._schema.arguments, tokens):
        if slot.kwarg_only:
            kwargs[slot.name] = args[token]
        else:
            inputs.append(args[token])
    if precision:
        def cpu(value):
            return references[value.data_ptr()].reshape(value.shape) if isinstance(value, torch.Tensor) else value
        reference = fn(*map(cpu, inputs), **{k: cpu(v) for k, v in kwargs.items()})
    ret = fn(*inputs, **kwargs)
    if ret.data_ptr() != out.data_ptr():
        raise ValueError("replaced output")
    for slot, (raw, data, dtype) in memory.items():
        actual = data.cpu()
        if slot in outputs:
            expected = torch.tensor(case[slot]["expected"], dtype=dtype)
            if precision:
                expected = case[slot]
                base = raw[32:-32].view(dtype)
                logical = (base.as_strided(expected["shape"], expected["strides"]) if "strides" in expected
                           else base[:reference.numel()].reshape(reference.shape))
                logical.copy_(reference)
            else:
                raw[32:-32].copy_(expected.view(torch.uint8))
        if not torch.equal(actual, raw):
            raise ValueError("storage or precision mismatch: " + slot)


def run(request, target):
    import torch
    if target.startswith("npu"):
        import torch_npu  # noqa: F401
    if target.startswith("mlu"):
        import torch_mlu  # noqa: F401
    dev = torch.device(target)
    if dev.type != {"cambricon": "mlu", "ascend": "npu"}.get(request["device"], "cuda"):
        raise ValueError("unexpected accelerator")
    backend = getattr(torch, dev.type)
    backend.set_device(dev)
    # CUDA-compatible ports share a dispatch key. Never label observations
    # from a different vendor runtime as the requested target.
    if dev.type == "cuda":
        vendor = ("metax" if "metax" in torch.__version__ or getattr(torch.version, "maca", None)
                  else "hygon" if torch.version.hip or getattr(torch.version, "dtk", None)
                  else "nvidia")
        if vendor != request["device"]:
            raise ValueError("wrong CUDA-compatible runtime")
    results = []
    with torch.no_grad(), backend.stream(backend.Stream()):
        for item in request["items"]:
            try:
                execute(torch, dev, item)
                if "float64" in item["types"]:
                    execute(torch, dev, item, precision=True)
                backend.synchronize()
                reason = ""
            except (RuntimeError, ValueError, TypeError, AttributeError, KeyError, OverflowError) as exc:
                reason = str(exc).strip().splitlines()[0][:240] if str(exc).strip() else type(exc).__name__
            results.append(dict(id=digest(item), reason=reason))
            print(item["key"], item["case"]["name"], reason or "passed", flush=True)
    return dict(torch=str(torch.__version__), device=request["device"], plan=digest(request), results=results)


def accepted(request, report, version):
    if (not version or report["torch"] != version or report["device"] != request["device"]
            or report["plan"] != digest(request) or len(report["results"]) != len(request["items"])):
        raise ValueError("ATen capability report does not match SDK or test plan")
    groups = {}
    for item, row in zip(request["items"], report["results"]):
        if row["id"] != digest(item) or not isinstance(row["reason"], str):
            raise ValueError("invalid ATen capability observation")
        groups.setdefault((item["key"], tuple(item["types"])), []).append(not row["reason"])
    result = {}
    for (key, types), tests in groups.items():
        if all(tests):
            result.setdefault(key, []).append(types)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("plan")
    make.add_argument("platform", choices=["nvidia", "metax", "hygon", "cambricon", "ascend"])
    probe = sub.add_parser("run")
    probe.add_argument("plan", type=Path)
    probe.add_argument("target")
    parser.add_argument("--output", type=Path, required=True)
    opt = parser.parse_args()
    result = (plan(Path(__file__).resolve().parents[1], opt.platform) if opt.command == "plan"
              else run(json.loads(opt.plan.read_text()), opt.target))
    opt.output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
