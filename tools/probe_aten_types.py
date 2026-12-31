"""Probe optional typed ATen overloads against the checked-in suite goldens.

Plan creation and verification need only the source tree. Only 'run' imports
Torch. Run it on an idle accelerator with the intended SDK and visibility mask.
A passing probe selects a candidate for the full native runner, never a default.
"""
import argparse
import hashlib
import itertools
import json
import math
import re
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _source():
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def plan(root, device, watch=lambda path: None):
    from dtype_variants import additional_cases
    from generate_contracts import read_contract
    from generate_suites import read_suite

    folder = root / "providers/common/aten/operators"
    watch(folder / "typed_bindings.json")
    bindings = json.loads((folder / "typed_bindings.json").read_text())
    blocked = {"uint16", "uint32", "uint64"}
    if device in ("cambricon", "ascend"):
        blocked.add("float64")
    items = []
    for key, binding in sorted(bindings.items()):
        watch(root / "contracts" / (key + ".json"))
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
                              defaults={a["name"]: a.get("default") for a in spec["attributes"]},
                              attribute_types={a["name"]: a["type"] for a in spec["attributes"]}))
    return dict(device=device, probe=_source(), items=items)


def _strides(shape):
    return [math.prod(shape[i + 1:]) for i in range(len(shape))]


def _positions(shape, strides):
    return [sum(i * step for i, step in zip(index, strides))
            for index in itertools.product(*(range(n) for n in shape))]


def _relayout(t, *, batch, padded, shape):
    """Preserve the logical golden, including signed zero, in another layout."""
    src = _positions(t["shape"], t.get("strides", _strides(t["shape"])))
    shape = ([batch] if batch else []) + shape
    strides = _strides(shape)
    if padded and strides:
        strides[0] += 1
    dst = _positions(shape, strides)
    result = dict(t, shape=shape, strides=strides)
    for key in ("values", "expected"):
        if key in t:
            values = [True if t.get('dtype') == 'bool' else 71] * (max(dst) + 1)
            for i, j in zip(dst, src * (batch or 1)):
                values[i] = t[key][j]
            result[key] = values
    return result


def _destination(item):
    outputs = [k for k in item["slots"] if "expected" in item["case"][k]]
    if len(outputs) != 1:
        raise ValueError("requires one caller-owned destination")
    return outputs[0]


def _variant(item, batch, padded):
    """Lift the reviewed tensor goldens over a leading batch of identical inputs.

    Keep the operation, output values and reduction axis fixed. The typed cast
    permits reshape only for a contiguous source, so test general strides with
    equal shapes. These transformations are probes, not new contract cases.
    """
    case = item["case"]
    attrs = {**item["defaults"], **case.get("attributes", {})}
    if batch and isinstance(attrs.get("dim"), int):
        rank = len(case[item["slots"][0]]["shape"])
        attrs["dim"] = attrs["dim"] % rank + 1
    if batch and "non_blocking" in attrs:
        attrs["non_blocking"] = not attrs["non_blocking"]
    changed = dict(case, attributes=attrs)
    for slot in item["slots"]:
        t = case[slot]
        shape = case["out"]["shape"] if padded and item["key"] == "conversion/cast" else t["shape"]
        changed[slot] = _relayout(t, batch=batch, padded=padded, shape=shape)
    return dict(item, case=changed)


def _domain(item):
    tensors = [item["case"][k] for k in item["slots"]]
    if 0 in item["case"][_destination(item)]["shape"]:
        return "empty"
    if any("strides" in t and any(n > 1 and s != d for n, s, d in zip(
            t["shape"], t["strides"], _strides(t["shape"]))) for t in tensors):
        return "strided"
    return "dense"


def trials(item):
    """A zero-element observation gives no evidence for a nonempty dtype."""
    forms = [("fixture", item)]
    if _domain(item) != "empty":
        for layout, padded in (("compact", False), ("padded", True)):
            forms.append((layout, _variant(item, False, padded)))
            forms.append((layout + "_batch", _variant(item, 2, padded)))
            if padded and _domain(forms[-2][1]) == "dense":
                forms.append((layout + "_batch_alt", _variant(item, 3, padded)))
    seen = set()
    for name, form in forms:
        group = _domain(form)
        k = digest(form)
        if k in seen:
            continue
        seen.add(k)
        yield name, group, form, False
        if group != "empty" and "float64" in form["types"]:
            yield name, group, form, True


class Mismatch(ValueError):
    """Separate exact storage checks from the numerical acceptance criterion."""

    def __init__(self, code, slot, detail=""):
        self.code = code
        super().__init__(f"{code}: {slot}" + (f" ({detail})" if detail else ""))


def _view(base, t):
    if "strides" in t:
        return base.as_strided(t["shape"], t["strides"])
    return base[:math.prod(t["shape"])].reshape(t["shape"])


def _compare(torch, slot, t, actual, raw, dtype, precision):
    if not torch.equal(actual[:32], raw[:32]):
        raise Mismatch("prefix_canary", slot)
    if not torch.equal(actual[-32:], raw[-32:]):
        raise Mismatch("suffix_canary", slot)
    if torch.equal(actual, raw):
        return
    if "expected" not in t:
        raise Mismatch("input_modified", slot)
    expected = raw[32:-32].view(dtype)
    got = actual[32:-32].view(dtype)
    padding = torch.ones(expected.numel(), dtype=torch.bool)
    _view(padding, t).fill_(False)
    # Compare storage bytes, even for floating point padding, before considering
    # tolerance. Older Torch lacks masked selection on several unsigned types.
    width = expected.element_size()
    if not torch.equal(actual[32:-32].view(-1, width)[padding], raw[32:-32].view(-1, width)[padding]):
        raise Mismatch("padding_modified", slot)
    if not got.is_floating_point():
        raise Mismatch("integer_mismatch", slot)
    a, b = _view(got, t).double(), _view(expected, t).double()
    # The ordinary arithmetic golden follows the same tolerance as the native
    # suite. Precision probes use an independent CPU oracle and a much stricter
    # threshold. Exact bit-preserving mappings must not hide a sign change.
    atol, rtol = float(t.get("atol", 1e-6)), float(t.get("rtol", 0))
    if precision:
        atol = rtol = 8 * torch.finfo(torch.float64).eps if t.get("atol") or t.get("rtol") else 0
    if (atol or rtol) and torch.allclose(a, b, atol=atol, rtol=rtol):
        return
    detail = f"max_abs={float((a-b).abs().max()):.12g}"
    if precision and torch.equal(a, b.float().double()) and not torch.equal(a, b):
        raise Mismatch("matches_fp32_roundtrip", slot, detail)
    raise Mismatch("low_bit_mismatch" if precision else "numeric_mismatch", slot, detail)


def _attributes(item):
    # A JSON integer assigned to a C++ double is a floating Scalar at dispatch.
    # Match the declared ABI before applying any operator binding conversions.
    args = {**item["defaults"], **item["case"].get("attributes", {})}
    for name, kind in item["attribute_types"].items():
        if kind in ("double", "float", "std::optional<double>", "std::optional<float>") and args[name] is not None:
            args[name] = float(args[name])
    return args


def execute(torch, dev, item, *, precision=False):
    case = item["case"]
    args = _attributes(item)
    op = item["binding"]["schema"].split("(")[0]
    symbol, _, overload = op.partition(".")
    if dev.type in ("npu", "mlu") and not torch._C._dispatch_has_kernel_for_dispatch_key(
            "aten::" + op, "PrivateUse1"):
        raise Mismatch("missing_registration", op)
    fn = getattr(getattr(torch.ops.aten, symbol), overload or "default")
    memory, references = {}, {}
    output = _destination(item)
    for slot, dtype in zip(item["slots"], item["types"]):
        t = case[slot]
        host = torch.tensor(t["values"], dtype=getattr(torch, dtype))
        if precision and dtype == "float64" and slot != output:
            host += torch.arange(1, host.numel() + 1, dtype=host.dtype) * (2.0 ** -37)
        raw = torch.nn.functional.pad(host.view(torch.uint8), (32, 32), value=165)
        # Force an independent allocation even on host-side control runs.
        data = raw.to(dev, copy=True)
        view = _view(data[32:-32].view(host.dtype), t)
        if view.dtype != host.dtype or (view.numel() and view.data_ptr() != data.data_ptr() + 32):
            raise Mismatch("storage_projection", slot)
        # Use independent contiguous tensors for the oracle. Replaying a
        # strided out kernel on CPU can share the very same layout defect.
        references[id(view)] = _view(host, t).contiguous()
        args[slot] = view
        memory[slot] = (raw, data, host.dtype)
    out = args[output]
    args.update(false=False, true=True, one=1, zero=0, output_type=out.dtype, grad_type=out.dtype,
                approximation="tanh" if args.get("tanh_approximation") else "none")
    if "alpha" in args:
        args["typed_alpha"] = args["alpha"] if out.is_floating_point() else int(args["alpha"])
    if item["key"] == "conversion/cast" and args["input"].shape != out.shape:
        old = args["input"]
        args["input"] = old.view(out.shape)
        references[id(args["input"])] = references[id(old)].view(out.shape)
    inputs, kwargs = [], {}
    tokens = item["binding"]["arguments"].split()
    if len(tokens) != len(fn._schema.arguments):
        raise Mismatch("schema_arity", op)
    for slot, token in zip(fn._schema.arguments, tokens):
        if slot.kwarg_only:
            kwargs[slot.name] = args[token]
        else:
            inputs.append(args[token])
    raw, _, dtype = memory[output]
    if precision:
        def cpu(value):
            return references[id(value)] if isinstance(value, torch.Tensor) else value
        reference = fn(*map(cpu, inputs), **{k: cpu(v) for k, v in kwargs.items()})
        _view(raw[32:-32].view(dtype), case[output]).copy_(reference)
    else:
        expected = torch.tensor(case[output]["expected"], dtype=dtype)
        _view(raw[32:-32].view(dtype), case[output]).copy_(_view(expected, case[output]))
    before = (out.data_ptr(), out.shape, out.stride(), out.untyped_storage().data_ptr())
    ret = fn(*inputs, **kwargs)
    if (ret.data_ptr(), ret.shape, ret.stride(), ret.untyped_storage().data_ptr()) != before:
        raise Mismatch("replaced_output", output)
    for slot, (raw, data, dtype) in memory.items():
        _compare(torch, slot, case[slot], data.cpu(), raw, dtype, precision)


def _sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


# Match loaded components rather than every optional package on disk. A
# private-use extension can change without changing Torch's version.py.
_LIBRARY = re.compile(
    r"lib(?:torch(?:_cpu|_cuda|_hip|_mlu|_npu)?|c10(?:_cuda|_hip|_mlu)?|"
    r"cuda|cudart|mcruntime|amdhip64|hip_hcc|ascendcl|cnrt|cnnl|opapi)\.so(?:\.[0-9A-Za-z_+-]+)*$")


def _identity(torch, backend, dev):
    sdk = Path(torch.__file__).resolve().parent
    files = {sdk / "version.py"}
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(None, 5)
        if len(fields) == 6 and fields[-1].startswith("/") and _LIBRARY.fullmatch(Path(fields[-1]).name):
            files.add(Path(fields[-1]))
    architecture = backend.get_device_name(dev)
    if not architecture:
        raise ValueError("missing device architecture")
    if dev.type == "cuda":
        properties = backend.get_device_properties(dev)
        code = getattr(properties, "gcnArchName", None)
        if not code and hasattr(properties, "major") and hasattr(properties, "minor"):
            code = f"{properties.major}.{properties.minor}"
        if code:
            architecture = f"{architecture} ({code})"
    return dict(sdk=str(sdk), architecture=str(architecture), build=digest(torch.__config__.show()),
                files={str(p): _sha256(p) for p in sorted(files)})


def verify_sdk(report, sdk, watch):
    """Pure file check at configure time, without loading Torch or opening a device."""
    identity = report["identity"]
    sdk = sdk.resolve()
    if str(sdk) != identity["sdk"]:
        raise ValueError("ATen SDK path differs from probed installation")
    for filename, checksum in identity["files"].items():
        path = Path(filename)
        if not path.is_file() or _sha256(path) != checksum:
            raise ValueError(f"changed ATen capability dependency: {path.name}")
        watch(path)


def _stamp(report):
    return digest({k: v for k, v in report.items() if k != "receipt"})


def _observation(name, domain, item, precision):
    return dict(name=name, id=digest(item), domain=domain, phase="precision" if precision else "golden")


def _probe(torch, dev, backend, item):
    checks = []
    for name, domain, form, precision in trials(item):
        check = _observation(name, domain, form, precision)
        try:
            execute(torch, dev, form, precision=precision)
            backend.synchronize()
            check.update(code="pass", reason="")
        except (RuntimeError, ValueError, TypeError, AttributeError, KeyError, OverflowError) as exc:
            # Preserve the SDK diagnostic including continuation lines. Never
            # reclassify an SDK error code as proof of a hardware limitation.
            message = str(exc).strip() or type(exc).__name__
            check.update(code=exc.code if isinstance(exc, Mismatch) else "sdk_error", reason=message)
        checks.append(check)
    return dict(id=digest(item), checks=checks,
                reason=next((c["reason"] for c in checks if c["reason"]), ""))


def run(request, target):
    if request.get("probe") != _source():
        raise ValueError("probe script changed after plan creation")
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
    if dev.type == "cuda":
        vendor = ("metax" if "metax" in torch.__version__ or getattr(torch.version, "maca", None)
                  else "hygon" if torch.version.hip or getattr(torch.version, "dtk", None)
                  else "nvidia")
        if vendor != request["device"]:
            raise ValueError("wrong CUDA-compatible runtime")
    results = []
    with torch.no_grad(), backend.stream(backend.Stream()):
        for item in request["items"]:
            row = _probe(torch, dev, backend, item)
            results.append(row)
            print(item["key"], item["case"]["name"], (row["reason"] or "passed").splitlines()[0], flush=True)
    report = dict(torch=str(torch.__version__), device=request["device"], plan=digest(request),
                  identity=_identity(torch, backend, dev), results=results)
    report["receipt"] = _stamp(report)
    accepted(request, report, report["torch"])
    return report


def _verify_identity(report):
    identity = report.get("identity")
    if not isinstance(identity, dict) or not isinstance(identity.get("files"), dict):
        raise ValueError("missing capability identity")
    sdk = Path(identity.get("sdk", ""))
    files = identity["files"]
    version = sdk / "version.py"
    if (not sdk.is_absolute() or not isinstance(identity.get("architecture"), str) or
            not identity["architecture"].strip() or not re.fullmatch("[0-9a-f]{64}", identity.get("build", "")) or
            str(version) not in files or not any(Path(f).name.startswith("libtorch_cpu.so") for f in files)):
        raise ValueError("incomplete capability identity")
    for f, sha in files.items():
        p = Path(f)
        if (not p.is_absolute() or (p != version and not _LIBRARY.fullmatch(p.name)) or
                not re.fullmatch("[0-9a-f]{64}", sha)):
            raise ValueError("unexpected capability dependency")
    if report.get("receipt") != _stamp(report):
        raise ValueError("capability receipt mismatch")


def accepted(request, report, version, *, domains=None):
    """Admit ordered tuples within measured layout classes only.

    Empty checks can grant an additional no-write path to an otherwise
    qualified profile. They cannot grant or revoke nonempty precision.
    """
    _verify_identity(report)
    if (not version or report["torch"] != version or report["device"] != request["device"]
            or request["probe"] != _source() or report["plan"] != digest(request)
            or len(report["results"]) != len(request["items"])):
        raise ValueError("ATen capability report does not match SDK or test plan")
    groups = {}
    for item, row in zip(request["items"], report["results"]):
        checks = row.get("checks", [])
        forms = list(trials(item))
        if (row["id"] != digest(item) or not forms or len(checks) != len(forms) or
                row.get("reason") != next((c["reason"] for c in checks if c["reason"]), "")):
            raise ValueError("invalid ATen capability observation")
        group = groups.setdefault((item["key"], tuple(item["types"])), {})
        for check, trial in zip(checks, forms):
            identity = _observation(*trial)
            if (any(check.get(k) != v for k, v in identity.items()) or not isinstance(check["reason"], str)
                    or (check["code"] == "pass") != (check["reason"] == "")):
                raise ValueError("invalid ATen capability check")
            group.setdefault(check["domain"], []).append(check["code"] == "pass")
    result = {}
    for (key, types), group in groups.items():
        allowed = sorted(layout for layout, checks in group.items() if all(checks))
        if set(allowed) - {"empty"}:
            result.setdefault(key, []).append(types)
            if domains is not None:
                domains.setdefault(key, {})["|".join(types)] = allowed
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
