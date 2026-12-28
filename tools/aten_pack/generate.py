"""Generate an isolated, typed functional ATen package from exact, tested schemas."""
import argparse
import copy
from functools import partial
import json
import re
import shutil
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from aten_pack.identity import bind_target
from aten_pack.semantics import auxiliary_checks
from aten_catalog import select
from generate_contracts import attribute_literal, expand_rule, read_contract, RULE_DTYPES, ATTRIBUTE_TYPES
from generate_suites import check_tensor
from dtype_variants import fixture_dtypes
from aten_pack import attributes, direct, fixtures, metadata, positive, precision, vjp
from aten_pack.samples import canonical, concrete_schema, merge, sample_id
from aten_pack.qualify import checksum

# Dense copies lose view identity. Don't publish a new API for e.g. real(x)
# on real inputs, even though upstream has a separate dispatcher schema.
REAL_DENSE_ALIASES = frozenset("""
    clone contiguous real conj conj_physical resolve_conj resolve_neg isreal
    neg_view sgn vdot matrix_adjoint matrix_hermitian view view_as
""".split())
QUARANTINE = ("as_strided", "convert_indices_from_", "ctc_loss_backward",
              "ctc_loss_with_log_alpha", "embedding_bag_backward", "embedding_bag_dense_backward",
              "segment_reduce_backward", "reshape_from_tensor", "native_dropout",
              "native_multi_head_attention", "transformer_encoder_layer_fwd",
              "pack_padded_sequence", "tensor_split_tensor", "embedding_bag_per_sample_weights_backward")


TYPES = {"int": ("int64_t", 0), "float": ("double", 0.0), "bool": ("bool", False),
         "number": ("double", 0.0), "List[int]": ("std::vector<int64_t>", [])}


def tensor_case(x, write, *, accept_empty=False):
    if isinstance(x, list):
        if not x:
            raise ValueError("empty list")
        return [tensor_case(t, write, accept_empty=accept_empty) for t in x]
    if x is None and not write:
        return None
    if not isinstance(x, dict) or not (x.get("values") or (write and accept_empty and
            0 in x.get("shape", ()) and x.get("values") == [])):
        raise ValueError("empty or non-tensor")
    t = copy.deepcopy(x)
    if t["dtype"] == "bool":
        t["values"] = list(map(int, t["values"]))
    if write:
        t["expected"] = t["values"]
        t["values"] = [0] * len(t["expected"])
        t["atol"] = {"float32": 1e-5, "float64": 1e-10, "float16": .001,
                     "bfloat16": .008}.get(t["dtype"], 0)
    check_tensor(t, write, RULE_DTYPES)
    return t


def decode(x):
    if isinstance(x, list):
        return [decode(i) for i in x]
    if isinstance(x, dict):
        if "torch" in x:
            return getattr(torch, x["torch"].split(".")[-1])
        return torch.tensor(x["values"], dtype=getattr(torch, x["dtype"])).reshape(x["shape"])
    return x


def lower(name, op, sample, *, backward=False, allow_rng=False, gradient=None,
          complex_inputs=(), complex_outputs=(), reference=None, defer_body=False, accept_empty=False, rules_dir="aten_pack"):
    if rules_dir not in ("aten_pack", "mutation"):
        raise ValueError("unknown dense rule directory")
    paired = bool(complex_inputs or complex_outputs)
    if paired:
        if backward or gradient or not set(complex_inputs).issubset(
                a.name for a in op.arguments if str(a.type) == "Tensor"):
            raise ValueError("complex inputs require plain forward tensor arguments")
        if not set(complex_outputs).issubset(
                i for i, r in enumerate(op.returns) if str(r.type) == "Tensor"):
            raise ValueError("complex outputs require plain tensor results")

    def complex_guard(key):
        t = f"a.{key}"
        return (f"if ({t}.ndim() == 0 || {t}.size({t}.ndim() - 1) != 2 || "
                f"({t}.dtype() != DataType::kFloat32 && {t}.dtype() != DataType::kFloat64)) "
                'return Support::No("expected real/imaginary pairs");')

    if not op.returns or any(str(arg.type) not in ("Tensor", "List[Tensor]") for arg in op.returns):
        raise ValueError("non-tensor output")
    (args, kwargs), result = sample
    attrs, signature, checks, calls, outputs = [], [], [], [], []
    case = dict(name="dense", attributes={})
    real = []
    uses_output_device = False
    for i, arg in enumerate(op.arguments):
        if arg.alias_info and arg.alias_info.is_write:
            raise ValueError("mutable")
        supplied = i < len(args) or arg.name in kwargs
        value = args[i] if i < len(args) else kwargs.get(arg.name, arg.default_value)
        if not supplied and not arg.has_default_value():
            raise ValueError("required argument missing")
        kind = str(arg.type)
        if kind in ("Tensor", "Optional[Tensor]", "List[Tensor]", "List[Optional[Tensor]]"):
            if kind == "List[Optional[Tensor]]" and (backward or any(t is None for t in value)):
                raise ValueError("only fully specified tensor indices are supported")
            key = "input_" + arg.name
            field = {"read": key}
            if kind != "Tensor":
                field["list" if kind.startswith("List[") else "optional"] = True
            signature.append(field)
            case[key] = tensor_case(value, False)
            checks.append(f"f.read(a.{key});")
            if arg.name in complex_inputs:
                checks.append(complex_guard(key))
                calls.append(f"boxed::push_complex(s, a.{key});")
                real.append(torch.view_as_complex(decode(value)))
                continue
            if kind == "List[Optional[Tensor]]":
                calls.append(f"boxed::push_indices(s, a.{key});")
            else:
                calls.append(f"boxed::push(s, a.{key});")
        elif (str(arg.real_type) == "Optional[ScalarType]" and not supplied
              and arg.has_default_value() and type(arg.default_value) is int):
            calls.append(f"s.push_back(*op.schema().arguments().at({i}).default_value());")
            if op.name not in {"aten::tril_indices", "aten::triu_indices"}:
                raise ValueError("unreviewed integer dtype default")
            real.append(torch.int64)
            continue
        elif str(arg.real_type) in attributes.SUPPORTED:
            attr, stored, expr, decoded = attributes.encode(arg, value, supplied)
            if attr:
                attrs.append(attr)
                case["attributes"][attr["name"]] = stored
            elif backward or str(op.returns[0].type) == "List[Tensor]":
                raise ValueError("device binding requires scalar tensor output")
            else:
                uses_output_device = True
            calls.append(f"s.emplace_back({expr});")
            real.append(decoded)
            continue
        else:
            optional = kind.startswith("Optional[")
            base = kind[9:-1] if optional else kind
            if base not in TYPES:
                if not arg.has_default_value() or (supplied and value != arg.default_value):
                    raise ValueError("requires " + str(arg.real_type))
                calls.append(f"s.push_back(*op.schema().arguments().at({i}).default_value());")
                real.append(arg.default_value)
                continue
            typ, default = TYPES[base]
            if base == "number" and name.startswith(("bitwise_", "lshift", "rshift")):
                typ, default = "int64_t", 0
            if optional:
                typ = f"std::optional<{typ}>"
            if typ not in ATTRIBUTE_TYPES:
                raise ValueError("unsupported " + typ)
            if arg.has_default_value():
                default = arg.default_value
            if base == "number" and "double" in typ and value is not None:
                value = float(value)
            key = "param_" + arg.name
            attr = dict(name=key, type=typ, default=default)
            if typ == "double":
                attr["equality"] = "representation"
            attribute_literal(typ, value)
            attribute_literal(typ, default)
            attrs.append(attr)
            case["attributes"][key] = value
            calls.append(f"boxed::push(s, v.{key});")
        real.append(decode(value))
    if any(case["attributes"].get(k) for k in ("param_dropout", "param_dropout_p", "param_unsafe")):
        raise ValueError("unsafe or random mode")
    if not any(case[f["read"]] is not None for f in signature) and not (
            not signature and uses_output_device):
        raise ValueError("no dispatch tensor")
    # A traced call may depend on hidden state, tensor strides or scalar
    # promotion. Replay exactly what the typed wrapper can represent.
    ns, symbol = op.name.split("::")
    if ns != "aten":
        raise ValueError("only ATen dispatcher schemas are accepted")
    fn = getattr(getattr(getattr(torch.ops, ns), symbol), op.overload_name or "default")
    if str(fn._schema) != str(op):
        # Permit only scalar integer parameters changing representation.
        # The target manifest and C++ call still use the exact device schema.
        if concrete_schema(str(fn._schema)) != concrete_schema(str(op)):
            raise ValueError("reference schema drift")
    pos = [v for a, v in zip(op.arguments, real) if not a.kwarg_only]
    named = {a.name: v for a, v in zip(op.arguments, real) if a.kwarg_only}
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        state = torch.get_rng_state()
        actual = (reference or fn)(*pos, **named)
        if complex_outputs:
            values = [actual] if len(op.returns) == 1 else list(actual)
            for index in complex_outputs:
                values[index] = torch.view_as_real(values[index].resolve_conj())
            actual = values[0] if len(values) == 1 else tuple(values)
        if not allow_rng and not torch.equal(state, torch.get_rng_state()):
            raise ValueError("RNG dependency")
    if result is None:
        # An explicit precision probe requests new goldens at the converted dtype.
        result = fixtures._encode(actual)
    results = result if len(op.returns) != 1 else [result]
    original = len(signature)
    for i, arg in enumerate(op.returns):
        key = f"out{i}"
        field = {"write": key}
        if str(arg.type) != "Tensor":
            field["list"] = True
        signature.append(field)
        case[key] = tensor_case(results[i], True, accept_empty=accept_empty)
        writer = "write_optional_empty" if accept_empty else "write"
        checks.append(f"f.{writer}(a.{key});")
        check = "check"
        if i in complex_outputs:
            checks.append(complex_guard(key))
            check = "check_complex"
        statement = f"r.{check}(a.{key}, s.at({i}));"
        outputs.append(auxiliary_checks(op.name).get(statement, statement))
    torch.testing.assert_close(actual, decode(result), equal_nan=False)
    preamble = ""
    post = ""
    semantics = "Materialize the functional result of "
    if gradient is not None:
        cotangent, derivatives = gradient.reference(real)
        case = {k: v for k, v in case.items() if not k.startswith("out")}
        args = {arg.name: i for i, arg in enumerate(op.arguments)}
        case["grad_output"] = tensor_case(cotangent, False)
        signature = [{"read": "grad_output"}] + [
            f for f in signature[:original] if f["read"][6:] not in gradient.metadata]
        checks = [f'f.read(a.{field["read"]});' for field in signature]
        outputs = []
        for j, key in enumerate(gradient.wrt):
            dst = f"out{j}"
            signature.append({"write": dst})
            case[dst] = tensor_case(derivatives[j], True)
            checks.append(f"f.write(a.{dst});")
            calls[args[key]] = (f"tape.metadata(s, a.{dst});" if key in gradient.metadata else
                                f"tape.input(s, a.input_{key});")
            outputs.append(f"r.check(a.{dst}, grads.get({j}));")
            if key in gradient.metadata:
                del case["input_" + key]
        preamble = "boxed::Tape tape;"
        post = ("tape.backward(s, {a.grad_output}); auto grads = s.at(0).toTensorList(); "
                f'TORCH_CHECK(grads.size() == {len(derivatives)}, "unexpected gradient count");')
        semantics = ("First derivatives in order " + ", ".join(gradient.wrt) +
                     ". Output metadata supplies shapes for value-independent inputs " +
                     (", ".join(gradient.metadata) or "(none)") + ". Recompute ")
    elif backward:
        cotangents, derivatives = vjp.fixture(fn, pos, named)
        case = {k: v for k, v in case.items() if not k.startswith("out")}
        case["cotangents"] = tensor_case(cotangents, False)
        case["out0"] = tensor_case(derivatives, True)
        signature = signature[:original] + [{"read": "cotangents", "list": True},
                                           {"write": "out0", "list": True}]
        checks = checks[:original] + ["f.read(a.cotangents);", "f.write(a.out0);"]
        calls = [x.replace("boxed::push(s, a.", "tape.input(s, a.") for x in calls]
        outputs = ["r.check(a.out0, s.at(0));"]
        preamble = "boxed::Tape tape;"
        post = "tape.backward(s, a.cotangents);"
        semantics = ("First-order vector-Jacobian product. Cotangents correspond to all floating "
                     "results, gradients to all floating arguments in schema and list order. "
                     "Recompute the forward pass of ")
    spec = dict(id="infini." + name, version=1, overload="Tensor.out", signature=signature,
                attributes=attrs, rule={"header": f"{rules_dir}/{name}.h",
                "symbol": "infini::ops::rules::dense::validate_" + name, "version": 1},
                semantics=semantics + str(op),
                limits="Nonempty dense disjoint destinations. Unexposed parameters use schema defaults. "
                       "ATen checks argument constraints and result metadata during execution.")
    required = {"param_" + a.name for a in op.arguments if not a.has_default_value()}
    spec["functional"] = dict(required=[a["name"] for a in attrs if a["name"] in required],
                              complex_inputs=["input_" + k for k in complex_inputs],
                              complex_outputs=["out" + str(i) for i in complex_outputs])
    # VJPs may have discarded forward-only indices and saved metadata.
    spec["dtypes"] = sorted(fixture_dtypes(expand_rule(spec), [case]))
    if accept_empty:
        spec["limits"] = spec["limits"].replace("Nonempty dense disjoint destinations.",
                                                 "Dense disjoint destinations, including empty results.")
    if paired:
        spec["limits"] += (" Complex tensors use a trailing dimension of real/imaginary pairs, "
                           f"inputs {list(complex_inputs)}, output indices {list(complex_outputs)}.")
    bad = copy.deepcopy(case)
    bad.update(name="overlapping_destination", expect_reject="contract")
    # A contract rejection must leave all caller buffers unchanged.
    for field in signature:
        if "write" in field:
            entry = bad[field["write"]]
            for t in (entry if isinstance(entry, list) else [entry]):
                t["expected"] = t["values"][:]
    dst = bad["out0"]
    if isinstance(dst, list):
        dst = dst[0]
    dst.update(shape=[2, 2], strides=[0, 1], values=[0]*4, expected=[0]*4)
    suite = dict(contract=f"infini.{name}@1:Tensor.out", component={"format": "tensor_cases"},
                 cases=[case, bad])
    guards = []
    for attr in attrs:
        if attr["name"] in {"param_dropout", "param_dropout_p", "param_unsafe"}:
            guards.append(f'if (v.{attr["name"]} != 0) return Support::No("unsafe or random mode");')
    header = f"""#pragma once
#include <{rules_dir}/dense.h>
namespace infini::ops::rules::dense {{
template<unsigned Version, class A, class V>
Support validate_{name}(const Context &, const A &a, const V &v, bool execution, bool) {{
  {' '.join(guards)}
  Footprints f;
  {' '.join(checks)}
  return f.check(execution);
}}
}}
"""
    cpp = "".join(w.capitalize() for w in name.split("_"))
    def implementation(fast=""):
        return f"""struct Impl{cpp} : Kernel<contracts::{cpp}> {{
  static Support accepts(const Args &, const Attrs &) {{ return Support::Yes(); }}
  static void run(const Args &a, const Attrs &v) {{
    static const auto op = c10::Dispatcher::singleton().findSchemaOrThrow("{op.name}", "{op.overload_name}");
    {preamble}
    boxed::Stack s;
    s.reserve({len(op.arguments) + 1});
    {' '.join(calls)}
    {fast}op.callBoxed(&s);
    {post}
    boxed::Results r;
    {' '.join(outputs)}
    r.commit();
  }}
}};
"""
    return spec, suite, header, implementation if defer_body else implementation(), cpp


def write_json(path, data):
    path.write_text(json.dumps(data, allow_nan=False, sort_keys=True) + "\n")


def replay_inputs(samples, primary, op, spec, suite, lower_sample, name, backward):
    log = {}
    keys = ["attributes"] + [f["read"] for f in spec["signature"] if "read" in f]

    def key(case):
        return canonical([case[k] for k in keys])

    seen = {key(c): c["name"] for c in suite["cases"] if "expect_reject" not in c}
    for item in samples:
        identity = sample_id(str(op), item)
        if item is primary:
            log[identity] = "dense"
            continue
        try:
            other, tests, *_ = lower_sample(name, op, item, backward=backward)
            if (dict(other, dtypes=spec["dtypes"]) != spec or
                    not set(other["dtypes"]).issubset(spec["dtypes"])):
                log[identity] = "outside base contract"
                continue
            case = tests["cases"][0]
            fingerprint = key(case)
            if fingerprint not in seen:
                case["name"] = "capture_" + identity[:16]
                seen[fingerprint] = case["name"]
                suite["cases"].append(case)
            log[identity] = seen[fingerprint]
        except (ValueError, AssertionError, TypeError, RuntimeError, AttributeError) as exc:
            log[identity] = "unreplayable: " + type(exc).__name__
    return log


def generate(out, captures, dispatch=None, *, mode="both", evidence=None, dtypes=(), include=None, supplement=None, sources=None):
    probes, original_dtypes, capture_log = {}, {}, {}
    existing = {path.stem for path in HERE.parents[1].glob("contracts/*/*.json")}
    schemas = [str(s) for s in torch._C._jit_get_all_schemas()]
    catalog = select(schemas, existing)
    # An existing forward contract may still lack its derivative. Use only
    # canonical matches, never aliases suppressed by the semantic inventory.
    forward = {k: v for k, v in select(schemas, set()).items() if k in existing}
    forward.update(catalog)
    gradients = dict(vjp.candidates(forward, existing))
    if "matrix_exp_backward" in catalog:
        gradients.pop("linalg_matrix_exp_backward", None)
    if mode == "backward":
        catalog = gradients
    elif mode == "both":
        if catalog.keys() & gradients.keys():
            raise ValueError("functional/VJP name collision")
        catalog.update(gradients)
    named_grads = {}
    if mode == "gradients":
        from aten_pack.gradients import prepare
        named_grads, catalog, captures = prepare()
        gradients = dict(catalog)
        if existing & set(catalog):
            raise ValueError("named gradient collides with an existing contract")
    extra_gaps = {}
    if supplement is not None:
        from aten_pack import extension
        if mode != "forward" or not dispatch:
            raise ValueError("extensions require a target and forward mode")
        catalog, captures, extra_gaps = extension.prepare(schemas, existing | set(supplement), dispatch)
        gradients = {}
    for sub in ["contracts/functional", "suites/functional", "include/aten_pack", "providers"]:
        (out / sub).mkdir(parents=True, exist_ok=False)
    for file in ["boxed.h", "vjp.h", "provider-package.cmake"]:
        shutil.copy(HERE / file, out)
    shutil.copy(HERE / "dense.h", out / "include/aten_pack")
    entries, gaps, active, derived = [], {}, {}, []
    gaps.update(extra_gaps)
    if dispatch is not None:
        if dispatch.get("device") not in {"cpu", "nvidia", "metax", "hygon", "cambricon", "ascend"}:
            raise ValueError("invalid target device")
        if not re.fullmatch(r"[A-Za-z0-9_.+-]+", dispatch.get("torch", "")):
            raise ValueError("invalid target version")
    if evidence is not None:
        if not dispatch or any(not evidence.get(k) or evidence[k] != dispatch.get(k)
                               for k in ("device", "torch")):
            raise ValueError("qualification belongs to another target")
    target = {key: dispatch[key] for key in ("device", "torch")} if dispatch else {}
    device = target.get("device", "cpu")
    # A composite dispatcher registration is insufficient for operators that
    # read raw data on the host. Never emit these in a device trial or a
    # qualified package.
    host_only = {"rowwise_prune"} if device != "cpu" else set()
    if evidence and host_only.intersection(evidence["qualified"]):
        raise ValueError("host-only operator in device qualification")
    if dispatch is not None:
        dispatch = dispatch["registrations"]
        if device in ("ascend", "cambricon"):
            dispatch = {s: keys for s, keys in dispatch.items() if "PrivateUse1" in keys}
        concrete = {}
        for s, keys in dispatch.items():
            if keys:
                concrete.setdefault(concrete_schema(s), []).append(s)
    for name, schema in catalog.items():
        backward = name in gradients
        base_name = name[:-9] if backward else name
        if base_name in host_only:
            gaps[name] = "host-only kernel despite composite dispatch registration"
            continue
        if base_name in REAL_DENSE_ALIASES:
            gaps[name] = "equivalent under dense real materialization"
            continue
        # The backward consumes a supplied mask and never draws random values.
        blocked = base_name.startswith(QUARANTINE) and base_name != "native_dropout_backward"
        if blocked or "_packed" in base_name or "Generator" in schema or "jagged" in base_name:
            gaps[name] = "needs index, state, storage or host metadata checks"
            continue
        if name.startswith(("fused_sgd", "fused_adagrad", "fused_adam", "amp_")) or name == "embedding_renorm":
            gaps[name] = "requires mutation and state review"
            continue
        if name == "all":
            name = "reduce_all"
        if name in {"instance_norm", "batch_norm_update_stats", "dropout", "feature_dropout",
                    "alpha_dropout", "feature_alpha_dropout", "rrelu_with_noise", "rrelu"}:
            gaps[name] = "requires state or RNG contract"
            continue
        if include is not None and name not in include:
            gaps[name] = "outside requested contract set"
            continue
        if dispatch is not None and not dispatch.get(schema):
            matches = concrete.get(concrete_schema(schema), [])
            if len(matches) != 1:
                gaps[name] = "missing registration or schema drift"
                continue
            schema = matches[0]
        samples = captures.get(schema, captures.get(concrete_schema(schema), []))
        if not samples:
            gaps[name] = "no reproducible fixture"
            continue
        op = torch._C.parse_schema(schema)
        try:
            torch._C._dispatch_find_schema_or_throw(op.name, op.overload_name)
        except RuntimeError:
            gaps[name] = "JIT-only schema"
            continue
        replay = partial(lower, gradient=named_grads.get(name))
        ordered = sorted(samples, key=lambda s: (len(canonical(s)), canonical(s)))
        for sample in ordered:
            try:
                spec, suite, header, body, cpp = replay(name, op, sample, backward=backward, defer_body=True)
                positive.augment(name, op, spec, suite, lower)
            except (ValueError, AssertionError, TypeError, RuntimeError, AttributeError) as exc:
                gaps[name] = str(exc).split("\n")[0][:160]
                continue
            break
        else:
            continue
        gaps.pop(name, None)
        if sources:
            # Retain every distinct, replayable input for this ABI. Extra
            # examples must not implicitly extend the qualified dtype domain.
            capture_log[name] = replay_inputs(ordered, sample, op, spec, suite, replay, name, backward)
        if dtypes:
            original_dtypes[name] = spec["dtypes"]
            probes[name] = precision.augment(name, op, sample, spec, suite, backward=backward,
                                             lower=replay, dtypes=dtypes)
        header = metadata.enhance(spec, suite, header, schema)
        path = out / f"contracts/functional/{name}.json"
        write_json(path, spec)
        read_contract(path)
        write_json(out / f"suites/functional/{name}.json", suite)
        (out / f"include/aten_pack/{name}.h").write_text(header)
        entries.append((name, body, cpp))
        active[name] = schema
        if backward:
            derived.append(name)
    def emit(directory, selected):
        routes = {}
        rendered = []
        for name, render, cpp in selected:
            fast = ""
            if name not in derived:
                op = torch._C.parse_schema(active[name])
                suite = json.loads((directory / f"suites/functional/{name}.json").read_text())
                fast, variant = direct.emit(op, dispatch, suite)
                if variant:
                    routes[name] = variant
            rendered.append((name, render(fast), cpp))
        write_json(directory / "out_routes.json", routes)
        selected = rendered
        for i in range(0, len(selected), 14):
            shard = selected[i:i+14]
            cls = f"AtenFunctional{mode.capitalize()}{i}"
            lines = ['#include "boxed.h"']
            if mode != "forward":
                lines.append('#include "vjp.h"')
            lines.extend(f"#include <infini/ops/contracts/{name}.h>" for name, _, _ in shard)
            lines.extend(["namespace {", "using namespace infini::ops;",
                          "using namespace infini::ops::aten_ops;"])
            lines.extend(body for _, body, _ in shard)
            lines.extend(["}", f"struct {cls} {{", "  static void publish(infini::ops::sdk::Registry &registry) {",
                          "    using namespace infini::ops::aten_ops;"])
            lines.extend(f"    bind<Impl{cpp}, true>(registry);" for _, _, cpp in shard)
            lines.extend(["  }", "};", f"INFINIOPS_IMPLEMENTATION(GROUP, {cls})", ""])
            (directory / f"providers/shard{i}.cc").write_text("\n".join(lines))
    if include is not None and set(include) != set(active):
        raise ValueError(f"requested contracts unavailable: {sorted(set(include) - set(active))}")
    if target:
        bind_target(out, device, target["torch"])
    emit(out, entries)
    if sources:
        write_json(out / "captures.json", dict(sources=sources, replay=capture_log))
    write_json(out / "manifest.json", dict(generated=active, unavailable=gaps, vjp=derived, reference=torch.__version__,
                                           precision=probes, trial=True, **target))
    if evidence is not None:
        from aten_pack.qualify import verify_screen
        verify_screen(out, evidence)
        if checksum(out) != evidence["package"]:
            raise ValueError("candidate package differs from the tested package")
        keep = set(evidence["qualified"])
        if not keep or keep & set(evidence["failed"]) or keep | set(evidence["failed"]) != set(active):
            raise ValueError("invalid qualification coverage")
        # Preserve the base contract when just one precision failed. Do not
        # remove original index, accumulator or result dtypes.
        for name in sorted(keep):
            if name not in probes:
                continue
            failed = evidence["failed_precision"].get(name, {})
            path = out / f"suites/functional/{name}.json"
            suite = json.loads(path.read_text())
            suite["cases"] = [case for case in suite["cases"]
                              if case["name"] not in {"dense_" + dt for dt in failed}]
            times = evidence["qualified"][name]["cases"]
            if set(times) != {suite["contract"] + "/" + c["name"] for c in suite["cases"]
                              if not c.get("expect_reject")}:
                raise ValueError(f"inconsistent precision evidence for {name}")
            write_json(path, suite)
            path = out / f"contracts/functional/{name}.json"
            spec = json.loads(path.read_text())
            for dt, reason in failed.items():
                if probes[name].get(dt) != "added":
                    raise ValueError(f"unknown precision failure for {name}")
                probes[name][dt] = "target rejected: " + reason
                if dt not in original_dtypes[name]:
                    spec["dtypes"].remove(dt)
            write_json(path, spec)
        # Regenerate groups from typed entries. Deleted contracts never appear
        # in registry code or installed headers, even in a partial qualification.
        for name in active.keys() - keep:
            for relative in ("contracts/functional/{}.json", "suites/functional/{}.json",
                             "include/aten_pack/{}.h"):
                (out / relative.format(name)).unlink()
            gaps[name] = evidence["failed"][name]
        for path in (out / "providers").glob("shard*.cc"):
            path.unlink()
        emit(out, [entry for entry in entries if entry[0] in keep])
        active = {k: v for k, v in active.items() if k in keep}
        write_json(out / "manifest.json", dict(
            generated=active, unavailable=gaps, vjp=[k for k in derived if k in keep],
            reference=torch.__version__, device=evidence["device"], torch=evidence["torch"],
            precision={k: v for k, v in probes.items() if k in keep},
            trial=True, screened_from=dict(package=evidence["package"], library=evidence["library"])))
    print(out, len(active), len(gaps))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("captures", type=Path, nargs="*")
    parser.add_argument("--dispatch", type=Path, required=True)
    parser.add_argument("--mode", choices=("forward", "backward", "both", "gradients"), default="both")
    parser.add_argument("--precision", choices=precision.DTYPES, nargs="+", default=[],
                        help="add independently replayed low-precision cases to qualification")
    parser.add_argument("--supplement", type=Path,
                        help="extend an existing functional manifest, require --mode forward")
    parser.add_argument("--include", type=Path, help="one requested contract name per line")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--trial", action="store_true", help="build an unqualified test candidate")
    group.add_argument("--evidence", type=Path, help="qualify.py result for the same target")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.mode == "gradients":
        if args.captures or args.supplement:
            parser.error("named gradients use their declared fixtures")
    elif bool(args.captures) == bool(args.supplement):
        parser.error("provide either capture files or --supplement")
    dispatch = json.loads(args.dispatch.read_text())
    base = json.loads(args.supplement.read_text()) if args.supplement else None
    if base and any(base.get(k) != dispatch.get(k) for k in ("device", "torch")):
        parser.error("supplement target differs from the base SDK")
    samples, sources = merge(args.captures)
    if args.out.exists():
        parser.error("output directory must be new")
    import tempfile
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as staging:
        target = Path(staging) / "candidate"
        generate(target, samples, dispatch, sources=sources,
                 include=set(args.include.read_text().split()) if args.include else None,
                 supplement=base["generated"] if base is not None else None,
                 dtypes=tuple(dict.fromkeys(args.precision)), mode=args.mode,
                 evidence=json.loads(args.evidence.read_text()) if args.evidence else None)
        target.rename(args.out)
