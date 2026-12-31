"""Adapt reviewed, caller-allocated contracts to the target ATen headers."""

import json
import re
from pathlib import Path


# Same spelling alone does not establish semantics. In particular, relu permits
# partial overlap and gelu has attributes. Neither is a plain unary out call.
_FAMILIES = {
    "activation": "hardsigmoid hardswish log_sigmoid mish sigmoid silu tanh",
    "arithmetic": (
        "abs acos acosh asin asinh atan atanh ceil cos cosh deg2rad digamma erf "
        "erfc erfinv exp exp2 expm1 floor frac i0 is_inf is_nan lgamma log log10 "
        "log1p log2 neg rad2deg reciprocal round rsqrt sign sin sinc sinh sqrt tan trunc"
    ),
}
_PREDICATES = {"is_inf": "isinf", "is_nan": "isnan"}
_DTYPES = {"float16": "kFloat16", "bfloat16": "kBFloat16", "float32": "kFloat32",
           "float64": "kFloat64", "bool": "kBool", "int8": "kInt8", "int16": "kInt16",
           "int32": "kInt32", "int64": "kInt64", "uint8": "kUInt8", "uint16": "kUInt16",
           "uint32": "kUInt32", "uint64": "kUInt64"}
_FLOATS = {"float16", "bfloat16", "float32", "float64"}
_TYPED_FILE = Path(__file__).with_name("typed_bindings.json")
_TYPED = json.loads(_TYPED_FILE.read_text(encoding="utf-8"))
_DEVICES = {"cpu", "nvidia", "hygon", "metax", "cambricon", "ascend"}
_SHARD_SIZE = 8

# These ATen out overloads have only composite registrations on the tested
# vendor builds. Do not accept arbitrary composites: some aliases reach a
# missing kernel and trigger the vendor's implicit CPU fallback.
_VERIFIED_COMPOSITES = {
    ("ascend", "2.11.0"): {"deg2rad", "rad2deg", "isinf", "isnan"},
    ("cambricon", "2.12.0"): {"deg2rad", "rad2deg", "isinf", "isnan", "log_sigmoid"},
}


def catalog():
    return _unary() + list(_TYPED)


def _unary():
    return [f"{family}/{name}" for family, names in _FAMILIES.items() for name in names.split()]


def _version(ctx):
    # Older SDKs define release macros in the API header. Newer versions
    # forward to a separate header-only package.
    for suffix in ("torch/csrc/api/include/torch/version.h", "torch/headeronly/version.h"):
        header = ctx.sdk / "include" / suffix
        if not header.is_file():
            continue
        ctx.watch(header)
        items = dict(re.findall(r"#\s*define\s+TORCH_VERSION_(MAJOR|MINOR|PATCH)\s+(\d+)",
                                header.read_text(encoding="utf-8")))
        if len(items) == 3:
            return ".".join(items[k] for k in ("MAJOR", "MINOR", "PATCH"))
    return None


def _limits(ctx, version):
    """Bound exceptions to the backend, contract and optionally SDK release."""
    result, skipped = {}, {}
    applied = []
    path = ctx.root / "limits.json"
    ctx.watch(path)
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise ValueError("Expected a list of ATen device exclusions")
    for item in records:
        if (set(item) - {"version"} != {"contract", "device", "exclude", "reason"}
                or item["contract"] not in catalog() or item["device"] not in _DEVICES
                or not isinstance(item["reason"], str) or not item["reason"].strip()
                or item["exclude"] != "all" and (
                    not isinstance(item["exclude"], list) or not item["exclude"]
                    or not set(item["exclude"]) <= _DTYPES.keys())
                or "version" in item and not re.fullmatch(r"\d+\.\d+\.\d+", item["version"])):
            raise ValueError(f"Invalid ATen device exclusion: {item}")
        if item["device"] == ctx.device and (not version or item.get("version", version) == version):
            if item["exclude"] == "all":
                skipped[item["contract"]] = item["reason"]
            else:
                result.setdefault(item["contract"], set()).update(item["exclude"])
                applied.append(item)
    ctx.metadata["dtype_exclusions"] = applied
    return result, skipped


def _call(symbol, header):
    # Match only the exact two-argument ABI, even for overloads like round.
    # The typed cast also verifies the declaration with the target compiler.
    text = re.sub(r"//[^\n]*|/\*.*?\*/", " ", header, flags=re.S)
    tensor = r"(?:at::)?Tensor\s*&\s*"
    output = tensor + r"(?:\w+)?"
    source = r"const\s+" + output
    for suffix, first, second, order in [
        ("out", output, source, "OutFirst"), ("outf", source, output, "OutLast")
    ]:
        func = f"{symbol}_{suffix}"
        if re.search(rf"\b{tensor}{func}\s*\(\s*{first}\s*,\s*{second}\s*\)", text):
            return f"static_cast<{order}>(&at::{func})"
    return None


def _contract(ctx, key):
    path = ctx.contracts / (key + ".json")
    ctx.watch(path)
    contract = json.loads(path.read_text(encoding="utf-8"))
    name = path.stem
    predicate = name in _PREDICATES
    expected_rule = "floating_predicate_v1" if predicate else "unary_pointwise_v1"
    dtypes = set(contract["dtypes"])
    if (contract["id"] != f"infini.{name}" or contract["version"] != 1
            or contract["overload"] != "Tensor.out" or contract["rule"] != expected_rule
            or contract.get("attributes") or contract.get("invocation")
            or contract["signature"] != ["input", {"write": "out"}]
            or contract.get("output_aliasing", "disjoint") not in ("disjoint", "disjoint_or_exact_input")
            or not dtypes or not dtypes <= _FLOATS | ({"bool"} if predicate else set())):
        raise ValueError(f"Revisit ATen unary mapping after contract change: {key}")
    return dtypes - {"bool"}


def _probe(device, version, symbol):
    if device not in ("ascend", "cambricon"):
        return ""
    verified = symbol in _VERIFIED_COMPOSITES.get((device, version), ())
    return (", [] {\n"
            f'      static const bool available = has_device_out("aten::{symbol}", {str(verified).lower()});\n'
            "      return available;\n    }")


def _unit(name, entries):
    includes = sorted({f"#include {header}" for _, header, _, _ in entries})
    if any(probe for _, _, _, probe in entries):
        includes.append('#include "private_dispatch.h"')
    if any(impl.startswith('AccurateArc<') for _, _, impl, _ in entries):
        includes.append('#include "inverse_trig.h"')
    includes.extend(f"#include <infini/ops/contracts/{key.split('/')[-1]}.h>" for key, _, _, _ in entries)
    lines = ['#include "generated_unary.h"', *includes, "", f"struct {name} {{",
             "  static void publish(infini::ops::sdk::Registry &registry) {",
             "    using namespace infini::ops;", "    using namespace infini::ops::aten_ops;"]
    lines.extend(f"    bind<{impl}, true>(registry{probe});" for _, _, impl, probe in entries)
    lines.extend(["  }", "};", f"INFINIOPS_IMPLEMENTATION(GROUP, {name})", ""])
    return "\n".join(lines)


# Arguments in typed_bindings.json are public tensor/attribute names or
# one of these ABI conversions. Each generated provider issues one ATen
# dispatch into the supplied output(s), with no arithmetic fallback.
_CONVERSIONS = {
    "false": "false", "true": "true", "one": "1", "zero": "0",
    "approximation": 'attrs.tanh_approximation ? "tanh" : "none"',
    "typed_alpha": ("at::isIntegralType(out.scalar_type(), false) ? "
                    "at::Scalar(static_cast<int64_t>(attrs.alpha)) : at::Scalar(attrs.alpha)"),
    "output_type": "out.scalar_type()",
    "grad_type": "grad_input.scalar_type()",
    "axis_list": "at::IntArrayRef(&attrs.axis, 1)",
    "dims": "attrs.dim ? at::OptionalIntArrayRef(*attrs.dim) : at::OptionalIntArrayRef()",
}


def _typed_contract(ctx, key, binding):
    path = ctx.contracts / (key + ".json")
    ctx.watch(path)
    c = json.loads(path.read_text(encoding="utf-8"))
    names = [x if isinstance(x, str) else ">" + x["write"] for x in c["signature"]]
    attrs = [a["name"] + ":" + a["type"] for a in c.get("attributes", [])]
    public = f'{c["id"]}@{c["version"]}:{c["overload"]} ' + " ".join(names + attrs)
    if (public != "infini." + binding["contract"] or c.get("invocation")
            or c.get("output_aliasing", "disjoint") not in ("disjoint", "disjoint_or_exact_input")
            or not set(c["dtypes"]) <= _DTYPES.keys()):
        raise ValueError(f"Revisit ATen typed mapping after contract change: {key}")
    return c


def _typed_schema(ctx, ops, schema):
    symbol, _, overload = schema.partition("(")[0].partition(".")
    # The generated operator class fixes the overload (including Scalar vs
    # Tensor). A C++ implicit conversion must never silently select another.
    header = symbol.rstrip("_") + "_ops.h"
    path = ops / header
    if not path.is_file():
        return None
    ctx.watch(path)
    name = symbol + ("_" + overload if overload else "")
    text = path.read_text(encoding="utf-8")
    match = re.search(rf"struct\s+TORCH_API\s+{re.escape(name)}\s*\{{(.*?)\}};", text, re.S)
    if not match:
        return None
    signatures = re.findall(r'schema_str\s*=\s*"([^"]+)";', match.group(1))
    # Torch promoted diagonal from int to SymInt. Both accept concrete
    # contract int64 values, with no symbolic inputs or output inference.
    if symbol in ("triu", "tril"):
        signatures = [s.replace("SymInt diagonal", "int diagonal") for s in signatures]
    if signatures != [schema]:
        return None
    return header, symbol, overload, name


def load_capabilities(ctx, path):
    import probe_aten_types as probes

    ctx.watch(probes.__file__)
    release = ctx.sdk / "version.py"
    ctx.watch(release)
    version = re.findall(r"""(?m)^__version__[^=\n]*= *['"]([^'"]+)['"]""", release.read_text())
    if len(version) != 1:
        raise ValueError("missing or ambiguous ATen SDK version")
    request = probes.plan(ctx.contracts.parent, ctx.device, ctx.watch)
    report = json.loads(path.read_text())
    domains = {}
    profiles = probes.accepted(request, report, version[0], domains=domains)
    probes.verify_sdk(report, ctx.sdk, ctx.watch)
    ctx.metadata.update(capability_plan=probes.digest(request), capability_receipt=report["receipt"],
                        capability_identity=report["identity"], tested_profiles=profiles, tested_domains=domains)


def _layout_guard(slots, output, allowed):
    """No-write, contiguous and general strided domains qualify independently."""
    domains = set(allowed)
    if not (domains & {"dense", "strided"}) or domains - {"empty", "dense", "strided"}:
        raise ValueError("invalid ATen storage domains")
    conditions = []
    if not {"dense", "strided"} <= domains:
        contiguous = " && ".join(f"args.{s}.IsContiguous()" for s in slots)
        conditions.append(f"({contiguous})" if "dense" in domains else f"!({contiguous})")
    if "empty" in domains:
        return f"(!args.{output}.numel() || {conditions[0]})" if conditions else "true"
    return " && ".join([f"args.{output}.numel() != 0", *conditions])


def _typed_body(key, c, binding, targets, excluded, device, version, profiles=(), domains=None):
    inputs = [x for x in c["signature"] if isinstance(x, str)]
    outputs = [x["write"] for x in c["signature"] if isinstance(x, dict)]
    cls = c.get("cpp_name") or "".join(w.capitalize() for w in key.split("/")[1].split("_"))
    params = {x: f"view(args.{x})" for x in inputs}
    params.update({a["name"]: "attrs." + a["name"] for a in c.get("attributes", [])})
    params.update({x: x for x in outputs})
    params.update(_CONVERSIONS)
    if key == "conversion/cast":
        # copy_ broadcasts instead of reshaping. For contiguous sources a
        # shape change is a metadata-only view, with no temporary storage.
        params["input"] = ("(args.input.shape() == args.out.shape() ? view(args.input) : "
                           "view(args.input).view(out.sizes()))")
    audited = key == "linear_algebra/addmm"
    if audited:
        params.update({x: x for x in inputs})
    args = ", ".join(params[x] for x in binding["arguments"].split())
    guards = []
    if excluded:
        slots = [s if isinstance(s, str) else s["write"] for s in c["signature"]]
        tests = [f"args.{slot}.dtype() == DataType::{_DTYPES[t]}" for slot in slots for t in sorted(excluded)]
        blocked = "(" + " ||\n        ".join(tests) + ")"
        # Admit only the complete tested tuple, never a Cartesian product.
        for profile in profiles:
            if len(profile) != len(slots):
                raise ValueError("invalid argument profile")
            match = [f"args.{slot}.dtype() == DataType::{_DTYPES[t]}" for slot, t in zip(slots, profile)]
            match.append(_layout_guard(slots, outputs[0], (domains or {}).get("|".join(profile), ())))
            blocked += " && !(" + " && ".join(match) + ")"
        guards.append("(" + blocked + ")")
    # Explicit limitations of the corresponding ATen ABI.
    if key in ("linear_algebra/matmul", "linear_algebra/addmm"):
        guards.append("attrs.full_fp32")
    if key == "linear_algebra/addmm":
        guards.append("attrs.alpha == 0")
    if key == "conversion/cast":
        guards.append("(args.input.shape() != args.out.shape() && !args.input.IsContiguous())")
    if key == "activation/gelu_backward":
        # Finite FP32/BF16 values can overflow the tanh derivative's
        # intermediate square and produce a NaN in the saturated region.
        guards.append("(attrs.tanh_approximation && args.input.dtype() != DataType::kFloat16)")
    if key == "activation/gelu" and device == "ascend" and version in (None, "2.11.0"):
        # This SDK computes the tanh approximation even for approximate=none.
        guards.append("!attrs.tanh_approximation")
    if key == "arithmetic/floor_divide_integer_scalar":
        guards.append("(args.input.dtype() == DataType::kInt32 && attrs.divisor > INT32_MAX)")
    if key in ("arithmetic/addcdiv_scalar", "arithmetic/addcmul_scalar"):
        # ATen may reorder a non-unit scale relative to the product/quotient.
        guards.append("attrs.value != 1")
    lines = [f"struct Aten{cls} : Kernel<contracts::{cls}> {{",
             f"  using C = contracts::{cls};",
             "  static Support accepts(const C::Args &args, const C::Attrs &attrs) {"]
    if excluded:
        lines.append("    if (" + guards.pop(0) + ")")
        lines.append('      return Support::No("unqualified ATen storage type combination");')
    if guards:
        lines.append("    if (" + " ||\n        ".join(guards) + ")")
        lines.append('      return Support::No("outside qualified ATen overload domain");')
    lines.extend(["    return Support::Yes();", "  }",
                  "  static void run(const C::Args &args, const C::Attrs &attrs) {",
                  f"    if (!args.{outputs[0]}.numel()) return;"])
    if audited and device == "nvidia":
        lines.append("    initialize_cuda_dispatch();")
    for out in outputs:
        lines.append(f"    auto {out} = view(args.{out});")
    calls = [f"at::_ops::{name}::call({args});" for _, _, _, name in targets]
    if audited:
        (_, symbol, overload, _), = targets
        # Materialize all borrowed views before publishing the dispatcher
        # identity. The contract already checked every device against ctx.
        for x in inputs:
            lines.append(f"    auto {x} = view(args.{x});")
        tensors = [x for x in binding["arguments"].split() if x in inputs or x in outputs]
        identities = ", ".join(f"{x}.unsafeGetTensorImpl()" for x in tensors)
        lines.extend(["    {", f"      const void *impls[] = {{{identities}}};",
                      f'      detail::AtenCallScope scope({{C::key, "aten::{symbol}", "{overload}",',
                      f"          static_cast<int>(out.device().type()), out.device().index(), impls, {len(tensors)}}});",
                      f"      {calls[0]}", "    }"])
    elif len(calls) == 1:
        lines.append(f"    {calls[0]}")
    elif key == "arithmetic/compare_int64_scalar":
        lines.extend(["    if (attrs.less_than)", f"      {calls[0]}",
                      "    else", f"      {calls[1]}"])
    else:
        raise ValueError(f"unsupported overload selection for {key}")
    for out in outputs:
        lines.extend([f"    if ({out}.data_ptr() != args.{out}.data())",
                      '      throw std::runtime_error("ATen replaced caller-owned output");'])
    lines.extend(["  }", "};"])
    return "Aten" + cls, "\n".join(lines)


def _generate_typed(ctx, ops, restrictions, skipped):
    keys = list(_TYPED)
    private = ctx.device in ("ascend", "cambricon")
    for i in range(0, len(keys), _SHARD_SIZE):
        entries, includes, bodies, registrations = [], set(), [], []
        for key in keys[i:i + _SHARD_SIZE]:
            if not ctx.selected(key):
                continue
            binding = _TYPED[key]
            c = _typed_contract(ctx, key, binding)
            if key in skipped:
                ctx.skip(key, skipped[key])
                continue
            targets = [_typed_schema(ctx, ops, s) for s in binding["schema"].split(" | ")]
            if not all(targets):
                ctx.skip(key, "missing or incompatible ATen schema: " + binding["schema"])
                continue
            # Shell unsigned dtypes are not generally implemented by ATen.
            disabled = {"uint16", "uint32", "uint64"} | restrictions.get(key, set())
            if private:
                disabled.add("float64")
            excluded = disabled.intersection(c["dtypes"])
            if excluded == set(c["dtypes"]):
                ctx.skip(key, "all dtypes excluded for this ATen backend")
                continue
            if excluded:
                ctx.metadata["typed_exclusions"][key] = sorted(excluded)
            version = ctx.metadata["torch_version"]
            profiles = ctx.metadata.get("tested_profiles", {}).get(key, ())
            # Explicit version exclusions take precedence over optional probes.
            allowed = [p for p in profiles if not restrictions.get(key, set()).intersection(p)
                       and set(p) <= set(c["dtypes"]) and set(p).intersection(excluded)]
            if not version or tuple(map(int, version.split("."))) < (2, 4, 0):
                allowed = []
            if allowed:
                ctx.metadata.setdefault("typed_exceptions", {})[key] = allowed
            domains = ctx.metadata.get("tested_domains", {}).get(key, {})
            cls, body = _typed_body(key, c, binding, targets, excluded, ctx.device, version, allowed, domains)
            bodies.append(body)
            if key == "linear_algebra/addmm":
                includes.add('#include "../../../../src/aten_call_scope.h"')
                if ctx.device == "nvidia":
                    includes.add('#include "cuda_init.h"')
            entries.append(key)
            includes.update(f"#include <ATen/ops/{a[0]}>" for a in targets)
            includes.add(f"#include <infini/ops/contracts/{key.split('/')[-1]}.h>")
            probe = ""
            if private:
                includes.add('#include "private_dispatch.h"')
                tests = [f'has_device_out("aten::{symbol}", false, "{overload}")'
                         for _, symbol, overload, _ in targets]
                if key == "conversion/cast":
                    tests.append('has_device_out("aten::view", false, "")')
                probe = ", [] { static const bool ok = " + " && ".join(tests) + "; return ok; }"
            registrations.append(f"    bind<{cls}, true>(registry{probe});")
        if entries:
            shard = f"{i // _SHARD_SIZE:03d}"
            name = "AtenTyped" + shard
            lines = ['#include "execution.h"', *sorted(includes), "",
                     "namespace {", "using namespace infini::ops;",
                     "using namespace infini::ops::aten_ops;", *bodies, "} // namespace", "",
                     f"struct {name} {{",
                     "  static void publish(infini::ops::sdk::Registry &registry) {",
                     "    using namespace infini::ops::aten_ops;", *registrations,
                     "  }", "};", f"INFINIOPS_IMPLEMENTATION(GROUP, {name})", ""]
            ctx.emit(f"typed_{shard}.cc", "\n".join(lines), entries)


def generate(ctx):
    version = _version(ctx)
    ctx.metadata["torch_version"] = version
    restrictions, skipped = _limits(ctx, version)
    ops = ctx.sdk / "include/ATen/ops"
    if not ops.is_dir() or ctx.device not in _DEVICES:
        raise ValueError("Expected a supported ATen backend and target SDK include/ATen/ops")
    ctx.watch(ops)
    keys = _unary()
    for i in range(0, len(keys), _SHARD_SIZE):
        entries = []
        for key in keys[i:i + _SHARD_SIZE]:
            if not ctx.selected(key):
                continue
            dtypes = _contract(ctx, key)
            if key in skipped:
                ctx.skip(key, skipped[key])
                continue
            excluded = sorted(dtypes & restrictions.get(key, set()))
            if set(excluded) == dtypes:
                ctx.skip(key, "all input dtypes disabled for this device and SDK")
                continue
            name = key.split("/")[-1]
            symbol = _PREDICATES.get(name, name)
            path = ops / f"{symbol}.h"
            if not path.is_file():
                ctx.skip(key, f"missing ATen/ops/{symbol}.h")
                continue
            ctx.watch(path)
            call = _call(symbol, path.read_text(encoding="utf-8"))
            if not call:
                ctx.skip(key, f"no matching two-tensor at::{symbol}_out or _outf signature")
                continue
            header = f"<ATen/ops/{symbol}.h>"
            probe = _probe(ctx.device, version, symbol)
            cls = "".join(word.capitalize() for word in name.split("_"))
            blocked = "".join(", DataType::" + _DTYPES[t] for t in excluded)
            impl = f"UnaryOut<contracts::{cls}, {call}{blocked}>"
            if name in ("asin", "acos") and "float32" in excluded:
                impl = f"AccurateArc<{impl}, {str(name == 'acos').lower()}>"
            entries.append((key, header, impl, probe))
        if entries:
            shard = f"{i // _SHARD_SIZE:03d}"
            ctx.emit(f"unary_{shard}.cc", _unit("AtenUnary" + shard, entries),
                     [key for key, _, _, _ in entries])
    ctx.watch(_TYPED_FILE)
    ctx.metadata["typed_exclusions"] = {}
    _generate_typed(ctx, ops, restrictions, skipped)
