"""Lower functional schema families to host-only metadata rules and negative cases.

Rules depend on operator semantics, never on observed tensor sizes or specific
SDKs. A fixture is used only to instantiate a violation of an existing rule.
Re-materialize those rules on an unqualified generated package with
`python3 tools/aten_pack/metadata.py SOURCE DESTINATION` (no Torch needed).
"""
import argparse
import copy
import json
import re
from pathlib import Path
import shutil
import tempfile


_REDUCTIONS = frozenset("""
    argmin argmax amin amax aminmax all any count_nonzero logsumexp mean sum prod
    nanmean nansum median nanmedian std std_mean var var_mean
""".split())
_INDEXED = {"min", "max", "mode", "median", "nanmedian", "kthvalue", "topk",
            "sort", "cummax", "cummin"}
_COMPARE = {"lt", "gt", "le", "ge", "eq", "ne", "isclose"}
_PREDICATES = {"isfinite", "isnan", "isinf", "isposinf", "isneginf", "signbit"}
_BINARY = frozenset("""
    add sub mul div pow remainder bitwise_and bitwise_or bitwise_xor
    bitwise_left_shift bitwise_right_shift atan2 copysign float_power floor_divide
    fmax fmin fmod gcd hypot igamma igammac lcm maximum minimum nextafter
    xlogy special_xlog1py special_zeta _add_relu
""".split())
_PRESERVE = frozenset("""
    neg positive abs ceil round trunc floor frac bitwise_not channel_shuffle relu relu6
    hardshrink leaky_relu shrink softshrink selu celu elu threshold nan_to_num
    index_fill index_copy index_add index_reduce index_put put scatter scatter_add
    scatter_reduce masked_fill masked_scatter select_scatter slice_scatter diagonal_scatter
    flip fliplr flipud roll renorm tril triu square group_norm prelu
""".split())
_AXIAL = frozenset("""
    sort argsort cummin cummax cumsum cumprod logcumsumexp index_select index_fill
    index_add index_copy index_reduce scatter scatter_add scatter_reduce narrow
    unbind chunk split split_with_sizes tensor_split softmax log_softmax _safe_softmax
    glu select unfold
""".split())


def _items(obj):
    return obj if isinstance(obj, list) else [obj]


class Rules:
    """One plan drives both C++ guards and isolated violations of those guards."""

    def __init__(self, spec, schema):
        self.checks = []
        self.shapes = set()
        self.types = set()
        self.invalid_axis = False
        self.invalid_k = False
        self.invalid_attrs = {}
        self.count = False
        self.vjp = False
        self.fields = spec["signature"]
        self.inputs = {f["read"]: f for f in spec["signature"] if "read" in f}
        self.outputs = [f["write"] for f in spec["signature"] if "write" in f]
        self.attrs = {a["name"]: a["type"] for a in spec["attributes"]}
        if "cotangents" in self.inputs:
            self.vjp = True
            self.checks.append("functional_metadata::Gradients grads(a.out0);")
            for key in self.inputs:
                if key != "cotangents":
                    self.require(f"grads.consume(a.{key})", "gradient shape or dtype")
            self.require("grads.complete(a.cotangents)", "floating cotangents and one result per floating leaf")
            self.shapes.add("out0")
            self.types.add("out0")
        elif "grad_output" in self.inputs:
            self.require("functional_metadata::floating(a.grad_output)", "floating cotangent")
            for key in self.outputs:
                self.require(f"functional_metadata::floating(a.{key})", "floating derivative")
        else:
            roles = spec.get("functional", {})
            if not (roles.get("complex_inputs") or roles.get("complex_outputs")):
                self.forward(schema.split("(", 1)[0].split(".", 1)[0].removeprefix("aten::"))
        self.headers = set()
        self.extra_types = set()
        if set(self.outputs) != self.shapes:
            if __package__:
                from .metadata_families import complete
            else:
                from metadata_families import complete
            initial = self.types.copy()
            complete(self, schema.split("(", 1)[0].removeprefix("aten::"), spec.get("functional", {}))
            self.extra_types = self.types - initial

    def require(self, condition, reason):
        self.checks.append(f'if (!({condition})) return Support::No("expected {reason}");')

    def shape(self, key, condition):
        self.shapes.add(key)
        self.require(condition, key + " shape and valid dimensions")

    def dtype(self, key, condition):
        self.types.add(key)
        self.require(condition, key + " result dtype")

    def extended(self, op, simple):
        # Shape families are chosen by upstream symbol and operand roles.
        # Do not infer shape equality merely because one fixture matched.
        def match(key):
            self.shape("out0", f"a.out0.shape() == a.{key}.shape()")

        def preserve(key):
            match(key)
            self.dtype("out0", f"a.out0.dtype() == a.{key}.dtype()")

        def scalar():
            self.shape("out0", "a.out0.ndim() == 0")

        x = "a.input_self"
        if (op.startswith("special_") and op not in {"special_softmax", "special_log_softmax",
                "special_multigammaln", "special_logsumexp"}) or op in {
                "clamp_min", "clamp_max", "heaviside", "ldexp", "rsub", "where"}:
            if len(simple) == 2:
                self.shape("out0", f"functional_metadata::broadcast(a.{simple[0]}, a.{simple[1]}, a.out0)")
            elif len(simple) == 1 and not any(f.get("list") for f in self.fields):
                match(simple[0])
        elif op in {"searchsorted", "bucketize"} and "param_out_int32" in self.attrs:
            if "input_self" in simple:
                match("input_self")
            else:
                scalar()
            self.dtype("out0", "a.out0.dtype() == (v.param_out_int32 ? DataType::kInt32 : DataType::kInt64)")
        elif op == "isin":
            if "input_elements" in simple:
                match("input_elements")
            else:
                scalar()
            self.dtype("out0", "::infini::ops::detail::is_boolean_dtype(a.out0.dtype())")
        elif op in {"dot", "dist", "trace", "scalar_tensor", "vdot"}:
            scalar()
        elif op == "linear" and {"input_input", "input_weight"} <= set(simple):
            self.shape("out0", "functional_metadata::linear(a.input_input, a.input_weight, a.out0)")
        elif op == "_int_mm" and {"input_self", "input_mat2"} <= set(simple):
            self.shape("out0", "a.input_self.ndim() == 2 && a.input_mat2.ndim() == 2 && a.out0.ndim() == 2 && "
                       "a.input_self.size(1) == a.input_mat2.size(0) && a.out0.size(0) == a.input_self.size(0) && "
                       "a.out0.size(1) == a.input_mat2.size(1)")
            self.dtype("out0", "a.out0.dtype() == DataType::kInt32")
        elif op == "stack" and "input_tensors" in self.inputs and "param_dim" in self.attrs:
            self.shape("out0", "functional_metadata::stack(a.input_tensors, a.out0, v.param_dim)")
        elif op == "group_norm" and "input_input" in simple:
            preserve("input_input")
        elif op in {"native_dropout_backward", "hardsigmoid_backward", "hardswish_backward",
                    "hardtanh_backward", "softshrink_backward", "hardshrink_backward",
                    "leaky_relu_backward", "tanh_backward", "sigmoid_backward"} and len(simple) == 2:
            self.shape("out0", f"functional_metadata::broadcast(a.{simple[0]}, a.{simple[1]}, a.out0)")
            if op == "native_dropout_backward":
                self.dtype("out0", "a.out0.dtype() == a.input_grad_output.dtype()")
        elif op in {"smooth_l1_loss_backward", "soft_margin_loss_backward", "huber_loss_backward",
                    "binary_cross_entropy_backward"} and len(simple) == 3:
            self.shape("out0", "functional_metadata::broadcast_many(a.out0, "
                       "{&a.input_self, &a.input_target, &a.input_grad_output})")
        elif op.endswith("_window") and "param_window_length" in self.attrs:
            self.shape("out0", "a.out0.ndim() == 1 && v.param_window_length >= 0 && "
                       "a.out0.size(0) == static_cast<std::uint64_t>(v.param_window_length)")
        elif op.endswith("_backward") and len(self.outputs) == 1:
            for sizes in ("param_input_sizes", "param_input_size", "param_sizes", "param_self_sizes"):
                if self.attrs.get(sizes) == "std::vector<int64_t>" and op.startswith((
                        "select_", "slice_", "diagonal_", "upsample_", "_upsample_", "trace_",
                        "value_selecting_", "index_select_", "unfold_")):
                    self.shape("out0", f"functional_metadata::extents(a.out0, v.{sizes})")
                    break
            else:
                if "input_self" in simple and op.lstrip("_").startswith((
                        "adaptive_", "avg_pool", "max_pool", "fractional_max_pool", "reflection_pad",
                        "replication_pad", "cumprod", "gather", "glu_backward")):
                    match("input_self")
        elif "input_self" in simple:
            if op.lstrip("_").startswith(("upsample_", "adaptive_avg_pool")) and (
                    self.attrs.get("param_output_size") == "std::vector<int64_t>"):
                self.shape("out0", "functional_metadata::spatial(a.input_self, a.out0, v.param_output_size)")
                self.dtype("out0", "a.out0.dtype() == a.input_self.dtype()")
            elif op in {"linalg_inv", "linalg_inv_ex", "linalg_matrix_power", "linalg_cholesky",
                        "linalg_cholesky_ex", "linalg_matrix_exp", "cholesky_inverse", "linalg_det",
                        "linalg_slogdet", "linalg_eigh", "linalg_eigvalsh"}:
                self.require(f"functional_metadata::square_matrix({x})", "square matrices")
                if op in {"linalg_det", "linalg_slogdet"}:
                    self.shape("out0", f"functional_metadata::batch_prefix({x}, a.out0, 2)")
                elif op in {"linalg_eigh", "linalg_eigvalsh"}:
                    self.shape("out0", f"functional_metadata::batch_prefix({x}, a.out0, 1)")
                else:
                    preserve("input_self")
            elif op in {"reshape_as", "expand_as"} and "input_other" in simple:
                match("input_other")
                self.dtype("out0", "a.out0.dtype() == a.input_self.dtype()")
            elif op in {"bernoulli", "hardtanh", "fft_fftshift", "fft_ifftshift"} or op.startswith(
                    ("fake_quantize_per_", "_fake_quantize_learnable_")):
                preserve("input_self")
            elif op in {"histc", "bincount"}:
                self.shape("out0", "a.out0.ndim() == 1")
            elif op in {"meshgrid", "unbind", "where", "index"}:
                return
            elif op in {"tile", "repeat", "repeat_interleave", "flip", "tensor_split", "slice",
                        "expand", "unfold", "split", "select", "narrow", "roll", "diag", "diagonal",
                        "diag_embed", "diagflat", "pixel_shuffle", "pixel_unshuffle", "view_as",
                        "pad", "constant_pad_nd", "atleast_1d", "atleast_2d", "atleast_3d"}:
                if not any(f.get("list") for f in self.fields if "write" in f):
                    self.dtype("out0", "a.out0.dtype() == a.input_self.dtype()")

    def forward(self, op):
        x, y = "a.input_self", "a.out0"
        simple = [k for k, f in self.inputs.items() if not f.get("list") and not f.get("optional")]
        has_x = "input_self" in simple
        multi = "out1" in self.outputs
        dim = "v.param_dim" if "param_dim" in self.attrs else "std::optional<int64_t>{}"
        keep = "v.param_keepdim" if "param_keepdim" in self.attrs else "false"
        if op.startswith("_foreach_") and self.inputs.get("input_self", {}).get("list"):
            self.shape("out0", f"{x}.size() == {y}.size()")
            # Some foreach operators reduce each element to a scalar. Binary
            # foreach supports broadcasting, so only check list cardinality.
            return
        if op in {"ones", "zeros", "full"} and self.attrs.get("param_size") == "std::vector<int64_t>":
            self.shape("out0", f"functional_metadata::extents({y}, v.param_size)")
        if op in {"one_hot", "take_along_dim", "gather", "scatter", "scatter_add", "scatter_reduce"}:
            for key in ("input_self",) if op == "one_hot" else ("input_index", "input_indices"):
                if key in simple:
                    self.require(f"a.{key}.dtype() == DataType::kInt64", "int64 indices")
        if op in _PREDICATES | _COMPARE:
            self.dtype("out0", f"::infini::ops::detail::is_boolean_dtype({y}.dtype())")
        if op in _COMPARE | _BINARY:
            if len(simple) == 2:
                self.shape("out0", f"functional_metadata::broadcast(a.{simple[0]}, a.{simple[1]}, {y})")
            elif len(simple) == 1:
                self.shape("out0", f"a.{simple[0]}.shape() == {y}.shape()")
        if op in {"linspace", "logspace"} and self.attrs.get("param_steps") == "int64_t":
            self.shape("out0", "v.param_steps >= 0 && a.out0.ndim() == 1 && "
                       "a.out0.size(0) == static_cast<std::uint64_t>(v.param_steps)")
        if not has_x:
            if not self.checks:
                self.extended(op, simple)
            return
        if op in {"reshape", "ravel", "permute", "transpose", "t", "squeeze",
                  "unsqueeze", "unflatten", "flatten", "tile_copy", "rot90"}:
            self.count = True
            self.checks.append("std::size_t in_count, out_count;")
            self.shape("out0", "unary_detail::element_count(a.input_self, in_count) && "
                       "unary_detail::element_count(a.out0, out_count) && in_count == out_count")
            self.dtype("out0", "a.input_self.dtype() == a.out0.dtype()")
        if op in _AXIAL and self.attrs.get("param_dim") == "int64_t":
            self.invalid_axis = True
            self.require(f"functional_metadata::axis({x}, {dim})", "axis in range")
        if op in {"masked_fill", "masked_scatter"} and "input_mask" in simple:
            self.shape("out0", "functional_metadata::broadcast(a.input_self, a.input_mask, a.out0)")
        elif op in _PRESERVE | _PREDICATES | {"sort", "argsort", "cummin", "cummax", "cumsum",
                                            "cumprod", "logcumsumexp", "zeros_like", "ones_like",
                                            "full_like", "polygamma", "angle", "mvlgamma"}:
            self.shape("out0", f"{x}.shape() == {y}.shape()")
        if op in {"kthvalue", "topk"} and multi:
            self.invalid_axis = self.invalid_k = True
            top = "true" if op == "topk" else "false"
            self.shape("out0", f"functional_metadata::select_k({x}, {y}, {dim}, v.param_k, {top}, {keep})")
        elif op in _REDUCTIONS or (op in {"min", "max", "mode"} and multi):
            self.invalid_axis = "param_dim" in self.attrs
            reduction = f"functional_metadata::reduce({x}, {y}, {dim}, {keep})"
            # Logical reductions distinguish an explicitly empty list (no
            # dimensions) from None (all dimensions).
            if op in {"all", "any"} and "vector" in self.attrs.get("param_dim", ""):
                empty = (f"{dim} && {dim}->empty()" if "optional" in self.attrs["param_dim"]
                         else f"{dim}.empty()")
                reduction = f"({empty}) ? {x}.shape() == {y}.shape() : {reduction}"
            self.shape("out0", reduction)
        if op in {"argmin", "argmax", "argsort", "count_nonzero", "nonzero", "nonzero_static", "one_hot"}:
            self.dtype("out0", f"{y}.dtype() == DataType::kInt64")
        if op in _PRESERVE | {"amin", "amax", "aminmax", "index_select", "chunk_cat"} or (op in _INDEXED and multi):
            self.dtype("out0", f"{y}.dtype() == {x}.dtype()")
        indexed_pool = op.startswith(("adaptive_max_pool", "max_pool", "fractional_max_pool")) and not op.endswith("_backward")
        if multi and (op in _INDEXED or indexed_pool):
            self.dtype("out1", "a.out1.dtype() == DataType::kInt64")
            self.shape("out1", "a.out1.shape() == a.out0.shape()")
        if multi and op in {"aminmax", "std_mean", "var_mean"}:
            self.dtype("out1", "a.out1.dtype() == a.out0.dtype()")
            self.shape("out1", "a.out1.shape() == a.out0.shape()")

        if not self.checks:
            self.extended(op, simple)

    def header(self, source):
        if not self.checks:
            return source
        anchor = "  Footprints f;"
        if source.count(anchor) != 1:
            raise ValueError("expected a generated functional rule")
        includes = ("#include <infini/ops/detail/dtype.h>\n"
                    "#include <infini/ops/rules/functional_metadata.h>\n")
        if any("functional_metadata::broadcast_many" in c for c in self.checks):
            includes += "#include <infini/ops/rules/functional_broadcast.h>\n"
        if any("functional_metadata::" + f in c for c in self.checks
               for f in ("spatial(", "linear(", "stack(", "square_matrix(", "batch_prefix(")):
            includes += "#include <infini/ops/rules/functional_shapes.h>\n"
        for header in sorted(self.headers):
            includes += f"#include <infini/ops/rules/functional_{header}.h>\n"
        return source.replace("#pragma once\n", "#pragma once\n" + includes).replace(
            anchor, "  " + "\n  ".join(self.checks) + "\n" + anchor)

    def negatives(self, spec, suite):
        base = next(c for c in suite["cases"] if "expect_reject" not in c)

        def reject(name):
            c = copy.deepcopy(base)
            c.update(name="reject_" + name, expect_reject="contract")
            for key in self.outputs:
                for out in _items(c[key]):
                    out["expected"] = out["values"][:]
            suite["cases"].append(c)
            return c

        for key in sorted(self.shapes):
            bad = reject(key + "_shape")
            if self.count:
                out = bad[key]
                out.update(shape=[len(out["values"]) + 1], values=[*out["values"], 0],
                           expected=[*out["values"], 0])
            elif isinstance(bad[key], list) and not self.vjp:
                bad[key].append(copy.deepcopy(bad[key][0]))
            else:
                _items(bad[key])[0]["shape"].insert(0, 1)
        if self.vjp:
            bad = reject("gradient_count")
            bad["out0"].append(copy.deepcopy(bad["out0"][0]))
        for key in sorted((self.types - self.extra_types) or {"out0"}):
            if not _items(base[key]):
                continue
            old = _items(base[key])[0]["dtype"]
            # Prefer a role violation *inside* the contract-wide domain. If
            # semantics are deferred, exercise the public domain itself.
            candidates = ("float32", "int64", "int32", "int16", "int8", "uint8", "bool")
            other = next((dt for dt in candidates if key in self.types - self.extra_types and dt != old and
                          dt in spec["dtypes"]), None)
            if other is None:
                other = next((dt for dt in candidates if dt not in spec["dtypes"]), None)
            if other is None:
                continue
            if other not in spec["dtypes"]:
                suite["rejected_dtypes"] = sorted(set(suite.get("rejected_dtypes", [])) | {other})
            t = _items(reject(key + "_dtype")[key])[0]
            t["dtype"] = other
            t.pop("rtol", None)
            t.pop("atol", None)
        for key in sorted(self.extra_types):
            if not _items(base[key]):
                continue
            old = _items(base[key])[0]["dtype"]
            other = next((dt for dt in spec["dtypes"] if dt != old), None)
            if other is not None:
                tensor = _items(reject(key + "_role")[key])[0]
                tensor["dtype"] = other
                tensor.pop("rtol", None)
                tensor.pop("atol", None)
        for key, value in self.invalid_attrs.items():
            reject(key)["attributes"][key] = value
        if self.invalid_axis:
            bad = reject("axis")
            rank = max(1, len(bad["input_self"]["shape"]))
            bad["attributes"]["param_dim"] = [rank] if "vector" in self.attrs["param_dim"] else rank
        if self.invalid_k:
            reject("k")["attributes"]["param_k"] = -1


def _refresh_header(plan, source):
    """Remove only guards and includes emitted by this plan.

    The old metadata checks are a subset of the expanded relations. A
    user-defined check immediately before the metadata block remains intact.
    """
    anchor = "  Footprints f;"
    if source.count(anchor) != 1:
        raise ValueError("missing generated footprint")
    prefix, suffix = source.split(anchor)
    lines = prefix.splitlines(keepends=True)
    guards = {"  " + check + "\n" for check in plan.checks}
    while lines and lines[-1] in guards:
        lines.pop()
    includes = plan.header("#pragma once\n" + anchor).splitlines(keepends=True)
    generated = {line for line in includes if line.startswith("#include ")}
    return "".join(line for line in lines if line not in generated) + anchor + suffix


def _refresh_negatives(plan, spec, suite):
    """Refresh equivalent generated cases without discarding authored rejections."""
    count = len(suite["cases"])
    plan.negatives(spec, suite)
    generated = suite["cases"][count:]
    expected = {c["name"]: c for c in generated}
    retained = []
    for case in suite["cases"][:count]:
        owned = expected.get(case["name"])
        if owned is None:
            retained.append(case)
        elif case != owned:
            raise ValueError("conflicting generated rejection: " + case["name"])
    suite["cases"] = retained + generated


def enhance(spec, suite, header, schema):
    """Compile the same invariants for fresh capture and requalification."""
    family = spec["rule"]["symbol"].split("::")[-2]
    if family == "mutation" and len(spec["signature"]) == 1:
        source = next(c for c in suite["cases"] if "expect_reject" not in c)
        bad = copy.deepcopy(source)
        bad.update(name="reject_noncontiguous_self", expect_reject="contract")
        t = bad["self"]
        if len(t["shape"]) != 2 or min(t["shape"]) < 2:
            raise ValueError("expected a two-dimensional scalar mutation fixture")
        t.update(strides=[1, t["shape"][0]], expected=t["values"][:])
        suite["cases"].append(bad)
        return header
    if family != "dense":
        return header
    if __package__:
        from .semantics import upgrade
    else:
        from semantics import upgrade
    if spec["rule"]["version"] not in (1, 2):
        raise ValueError("unrecognized functional rule version")
    if spec["rule"]["version"] == 1:
        spec["limits"] += (" Validate declared metadata relations before dispatch."
                           " Resolve remaining constraints at execution before result copy.")
    header = upgrade(spec, schema, header, suite)
    plan = Rules(spec, schema)
    if spec["rule"]["version"] == 2:
        header = _refresh_header(plan, header)
    _refresh_negatives(plan, spec, suite)
    spec["rule"]["version"] = 2
    return plan.header(header)


def regenerate(source, destination):
    """Produce a fresh trial. Never carry forward a previous qualification."""
    if __package__:
        from .semantics import refresh_auxiliaries
    else:
        from semantics import refresh_auxiliaries
    if destination.exists() or source.resolve() in destination.resolve().parents:
        raise ValueError("use a new destination outside the source package")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        root = Path(temp) / "trial"
        shutil.copytree(source, root)
        manifest = json.loads((root / "manifest.json").read_text())
        added = 0
        processed = 0
        for name, schema in manifest["generated"].items():
            if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or not isinstance(schema, str):
                raise ValueError("expected a functional name and its schema")
            spec_path = root / "contracts/functional" / (name + ".json")
            spec = json.loads(spec_path.read_text())
            if spec["rule"]["symbol"].split("::")[-2] not in {"dense", "mutation"}:
                continue
            suite_path = root / "suites/functional" / (name + ".json")
            suite = json.loads(suite_path.read_text())
            before = len(suite["cases"])
            relative = Path(spec["rule"]["header"])
            if relative.is_absolute() or ".." in relative.parts or relative.name != name + ".h":
                raise ValueError("invalid functional rule path")
            header = root / "include" / relative
            if (spec["rule"]["symbol"].split("::")[-2] == "mutation"
                    and any(c["name"] == "reject_noncontiguous_self" for c in suite["cases"])):
                continue
            processed += 1
            header.write_text(enhance(spec, suite, header.read_text(), schema))
            if not any(f.get("read") in {"cotangents", "grad_output"} for f in spec["signature"]):
                refresh_auxiliaries(root, name, schema)
            for path, obj in ((spec_path, spec), (suite_path, suite)):
                path.write_text(json.dumps(obj, allow_nan=False, sort_keys=True) + "\n")
            added += len(suite["cases"]) - before
        if not processed:
            raise ValueError("no generated functional suites to update")
        manifest.pop("tested_library", None)
        manifest.pop("tested_package", None)
        manifest.pop("tested_runs", None)
        manifest.pop("tested_contents", None)
        manifest["trial"] = True
        (root / "manifest.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")
        root.rename(destination)
    return added


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print("new contract rejection cases:", regenerate(args.source, args.destination))
