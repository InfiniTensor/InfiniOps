"""Generate layout-aware ATen trials from the loaded target SDK."""
import argparse
import json
from pathlib import Path
import re
import shutil
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from device_catalog import canonical_name
from aten_pack.probe import probe
from aten_layout_pack import cases
from aten_pack.generate import lower, read_contract, write_json
from aten_pack.fixtures import _encode

# An operator owns semantics. The SDK registration key only selects available
# implementations. In particular a dense registration never admits sparse data.
OPS = {
    "sparse_hybrid_mm": (
        "hspmm", "Sparse", "indices values right", "out_indices out_values", "rows",
        "COO times dense. Return a hybrid COO tensor with one indexed and one dense dimension.",
        """auto lhs = matrix::coo(a.indices, a.values, v.rows, a.right.size(0));
    auto y = at::hspmm(lhs, view(a.right)).coalesce();
    result.check(a.out_indices, y._indices());
    result.check(a.out_values, y._values());"""),
    "sparse_addmm": (
        "sspaddmm", "Sparse", "base_indices base_values indices values right",
        "out_indices out_values", "rows alpha beta",
        "Return uncoalesced COO components for beta * base + alpha * lhs @ right.",
        """auto lhs = matrix::coo(a.indices, a.values, v.rows, a.right.size(0));
    auto base = matrix::coo(a.base_indices, a.base_values, v.rows, a.right.size(1));
    auto product = at::hspmm(lhs, view(a.right)).coalesce();
    auto rows = product.indices().reshape({-1, 1});
    auto width = static_cast<int64_t>(a.right.size(1));
    auto columns = at::arange(width, rows.options()).reshape({1, width});
    auto ij = at::stack({rows.expand({-1, width}).reshape({-1}),
                         columns.expand({rows.size(0), -1}).reshape({-1})});
    auto indices = at::cat({base._indices(), ij}, 1);
    auto values = at::cat({base._values().mul(v.beta), product.values().reshape({-1}).mul(v.alpha)});
    result.check(a.out_indices, indices);
    result.check(a.out_values, values);"""),
    "sparse_sampled_addmm": (
        "sparse_sampled_addmm", "SparseCsr", "offsets columns values lhs right",
        "out_offsets out_columns out_values", "alpha beta",
        "Evaluate beta * base + alpha * lhs @ right at all stored CSR positions, including explicit zeros.",
        """auto base = matrix::csr(a.offsets, a.columns, a.values, a.lhs.size(0), a.right.size(1));
    auto y = at::sparse_sampled_addmm(base, view(a.lhs), view(a.right), v.beta, v.alpha);
    result.check(a.out_offsets, y.crow_indices());
    result.check(a.out_columns, y.col_indices());
    result.check(a.out_values, y.values());"""),
    "pack_matrix_tiles": (
        "copy_", "", "input", "out", "block_rows block_columns",
        "Pack A into [column tiles, row tiles, block rows, block columns], without padding.",
        """auto x = view(a.input), dst = view(a.out);
    auto tiles = x.view({dst.size(1), dst.size(2), dst.size(0), dst.size(3)});
    dst.copy_(tiles.permute({2, 0, 1, 3}));"""),
    "matmul_tiled_rhs": (
        "mm", "", "lhs right", "out", "",
        "Multiply a matrix by a column-major grid of row-major tiles.",
        """auto x = view(a.lhs), tiles = view(a.right), dst = view(a.out);
    auto right = tiles.permute({1, 2, 0, 3}).reshape({x.size(1), dst.size(1)});
    at::mm_out(dst, x, right);""")
}


def registered(symbol, key):
    try:
        return torch._C._dispatch_has_kernel_for_dispatch_key("aten::" + symbol, key)
    except RuntimeError:
        return False


def available(symbol, kind, key, *, lookup=None):
    check = lookup or registered
    if symbol == "copy_":
        return check("copy_", key) or (
            key in ("CPU", "CUDA") and check("copy_", "CompositeExplicitAutograd"))
    if symbol == "mm":
        return check("mm.out", key) and check("mm", key)
    if symbol == "sspaddmm":
        # A declared sspaddmm.out can be a placeholder. Use the same ATen
        # decomposition everywhere, preserving explicit zeros and duplicates.
        return check("hspmm", kind + key) and check("_coalesce", kind + key)
    return check(symbol, kind + key)


def definition(name, op):
    symbol, kind, reads, writes, attrs, semantics, body = op
    reads, writes = reads.split(), writes.split()
    signature = [{"read": a} for a in reads] + [{"write": a} for a in writes]
    attributes = []
    for attr in attrs.split():
        if attr in ("alpha", "beta"):
            attributes.append(dict(name=attr, type="double", default=1., equality="representation"))
        else:
            attributes.append(dict(name=attr, type="int64_t", default=0))
    limit = "Nonempty contiguous components. Disjoint outputs. "
    if kind:
        limit += ("Int64 indices. The caller supplies the exact ATen result component sizes. "
                  "Execution validates index data and all result shapes before copying.")
    else:
        limit += "Both matrix extents must be divisible by their tile sizes."
    spec = dict(id="infini." + name, version=1, overload="Tensor.out",
                signature=signature, attributes=attributes, semantics=semantics, limits=limit,
                dtypes=["float32", "float64", "int64"] if kind else ["float16", "bfloat16", "float32"],
                rule=dict(header=f"aten_layout/{name}.h", version=1,
                          symbol="infini::ops::rules::matrix::validate_" + name))
    suite = dict(contract=f"infini.{name}@1:Tensor.out", component={"format": "tensor_cases"},
                 cases=cases.fixtures(name, reads, writes))
    checks = " ".join(f"f.{mode}(a.{key});" for field in signature for mode, key in field.items())
    header = f"""#pragma once
#include <aten_layout/rules.h>
namespace infini::ops::rules::matrix {{
template <unsigned Version, class A, class V>
Support validate_{name}(const Context &, const A &a, const V &v, bool execution, bool) {{
  static_assert(Version == 1);
  if (!{name}(a, v)) return Support::No("invalid matrix components or logical dimensions");
  dense::Footprints f;
  {checks}
  return f.check(execution);
}}
}}
"""
    if kind:
        body = "boxed::Results result;\n    " + body + "\n    result.commit();"
    return spec, suite, header, body


def provider(name, body, condition=""):
    cpp = "".join(s.capitalize() for s in name.split("_"))
    return f"""struct Impl{cpp} : Kernel<contracts::{cpp}> {{
  static Support accepts(const Args &a, const Attrs &v) {{
    {condition}
    return Support::Yes();
  }}
  static void run(const Args &a, const Attrs &v) {{
    {body}
  }}
}};
""", f"    bind<Impl{cpp}, true>(registry);"


def pooling():
    # Reuse the public functional contract for the logical result. The oneDNN
    # descriptor is owned by ATen and never masquerades as a dense tensor.
    name = "adaptive_avg_pool2d"
    op = torch.ops.aten.adaptive_avg_pool2d.default._schema
    x = torch.arange(48, dtype=torch.float32).reshape(1, 2, 4, 6)
    spec, suite, header, _, _ = lower(name, op, (_encode([[x, [2, 3]], {}]), None))
    for label, shape, target in [("global", (1, 8, 2, 3), [1, 1]), ("batch", (2, 3, 6, 4), [3, 1])]:
        x = torch.arange(1, 1 + torch.Size(shape).numel(), dtype=torch.float32).reshape(shape)
        n, c, h, w = shape
        m, k = target
        # Independent block reduction, without calling either pooling kernel.
        expected = x.view(n, c, m, h // m, k, w // k).mean((3, 5))
        suite["cases"].append(cases.sample(label, dict(input_self=x), dict(param_output_size=target),
                                           dict(out0=expected)))
    header = header.replace("<aten_pack/dense.h>", "<aten_layout/dense.h>")
    spec["rule"]["header"] = "aten_layout/" + name + ".h"
    condition = """const auto &x = a.input_self;
    const auto &size = v.param_output_size;
    if (x.ndim() != 4 || x.dtype() != DataType::kFloat32 || size.size() != 2 ||
        size[0] <= 0 || size[1] <= 0 || x.size(2) % size[0] || x.size(3) % size[1])
      return Support::No("expected rank-four float32 data and divisible pooling windows");"""
    body = """auto x = view(a.input_self).to_mkldnn();
    auto y = at::mkldnn_adaptive_avg_pool2d(x, v.param_output_size);
    boxed::Results result;
    result.check(a.out0, y.to_dense());
    result.commit();"""
    return spec, suite, header, body, condition


def generate(out, device, key, *, standalone_pool=False, inventory=None):
    if inventory is not None and (inventory["device"] != device or standalone_pool):
        raise ValueError("offline layout inventory must match target and excludes private CPU layouts")
    version = str(torch.__version__) if inventory is None else inventory["torch"]
    if not re.fullmatch(r"[A-Za-z0-9_.+-]+", version) or not re.fullmatch(r"[a-z0-9_]+", device):
        raise ValueError("invalid target")
    dispatch = (probe(canonical_name(device)) if inventory is None else inventory)["registrations"]
    empty = str(torch.ops.aten.empty.memory_format._schema)
    if key not in dispatch.get(empty, ()) or key.startswith("Composite"):
        raise ValueError("invalid dispatch key")
    for d in ("contracts/functional", "suites/functional", "include/aten_layout", "providers"):
        (out / d).mkdir(parents=True, exist_ok=False)
    for name in ("sparse.h", "provider-package.cmake"):
        shutil.copy(HERE / name, out)
    shutil.copy(HERE.parent / "aten_pack/boxed.h", out)
    shutil.copy(HERE / "rules.h", out / "include/aten_layout")
    shutil.copy(HERE.parent / "aten_pack/dense.h", out / "include/aten_layout")
    with (out / "provider-package.cmake").open("a") as config:
        config.write(f"""
file(STRINGS "${{INFINIOPS_ATEN_TORCH}}/version.py" _release REGEX "^__version__")
string(REGEX REPLACE "^[^=]*= *['\\\"]([^'\\\"]+)['\\\"].*$" "\\\\1" _version "${{_release}}")
if(NOT INFINIOPS_ATEN_DEVICE STREQUAL "{device}" OR NOT _version STREQUAL "{version}")
  message(FATAL_ERROR "ATen layout package requires {device} and Torch {version}")
endif()
""")
    active, unavailable, headers, bodies, bindings = {}, {}, ['#include "boxed.h"'], [], []
    def lookup(symbol, dispatch_key):
        if inventory is None:
            return registered(symbol, dispatch_key)
        op, _, variant = symbol.partition(".")
        try:
            schema = str(getattr(getattr(torch.ops.aten, op), variant or "default")._schema)
        except AttributeError:
            return False
        registry = inventory.get("layout_registrations", {}) if dispatch_key.startswith("Sparse") else dispatch
        return dispatch_key in registry.get(schema, ())

    for name, entry in OPS.items():
        symbol, kind = entry[:2]
        if not available(symbol, kind, key, lookup=lookup):
            unavailable[name] = "missing ATen " + kind + key + " implementation"
            continue
        active[name] = (symbol, definition(name, entry))
    if standalone_pool:
        if key == "CPU" and torch.backends.mkldnn.is_available() and registered(
                "mkldnn_adaptive_avg_pool2d", "MkldnnCPU"):
            active["adaptive_avg_pool2d"] = ("mkldnn_adaptive_avg_pool2d", pooling())
        else:
            unavailable["adaptive_avg_pool2d"] = "oneDNN backend unavailable"
    if not active:
        raise ValueError("target has no eligible layout implementations")
    generated = {}
    if any(k.startswith("sparse_") for k in active):
        headers.append('#include "sparse.h"')
    for name, (symbol, (spec, suite, header, *code)) in active.items():
        path = out / f"contracts/functional/{name}.json"
        write_json(path, spec)
        read_contract(path)
        write_json(out / f"suites/functional/{name}.json", suite)
        (out / f"include/aten_layout/{name}.h").write_text(header)
        headers.append(f"#include <infini/ops/contracts/{name}.h>")
        header_name = symbol.rstrip("_")
        if symbol == "sspaddmm":
            headers.extend(f"#include <ATen/ops/{op}.h>" for op in ("hspmm", "arange", "stack", "cat"))
        headers.append(f"#include <ATen/ops/{header_name}.h>")
        body, binding = provider(name, *code)
        bodies.append(body)
        bindings.append(binding)
        generated[name] = str(getattr(torch.ops.aten, symbol).default._schema)
    lines = headers + ["namespace {", "using namespace infini::ops;",
                       "using namespace infini::ops::aten_ops;"] + bodies + [
        "}", "struct AtenLayout {", "  static void publish(infini::ops::sdk::Registry &registry) {",
        "    using namespace infini::ops::aten_ops;"] + bindings + [
        "  }", "};", "INFINIOPS_IMPLEMENTATION(GROUP, AtenLayout)", ""]
    (out / "providers/layout.cc").write_text("\n".join(lines))
    report = dict(device=device, torch=version, generated=generated, unavailable=unavailable,
                  trial=True, dispatch_key=key)
    if "sparse_addmm" in active:
        report["decompositions"] = {"sparse_addmm": ["aten::hspmm", "aten::_coalesce",
                                    "aten::arange", "aten::stack", "aten::mul.Scalar", "aten::cat"]}
    write_json(out / "manifest.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--dispatch-key", required=True)
    parser.add_argument("--dispatch", type=Path, help="offline inventory from aten_pack/probe.py")
    parser.add_argument("--standalone-pool", action="store_true",
                        help="include the oneDNN implementation when the functional pooling contract is absent")
    parser.add_argument("--trial", action="store_true", required=True)
    args = parser.parse_args()
    inventory = json.loads(args.dispatch.read_text()) if args.dispatch else None
    print(generate(args.output, args.device, args.dispatch_key,
                   standalone_pool=args.standalone_pool, inventory=inventory))
