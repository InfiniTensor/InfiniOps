"""Generate an optional Marlin layout overload and independent tensor cases."""
import argparse
import json
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from aten_pack.identity import bind_target
from aten_pack.qualify import certify
from generate_contracts import read_contract
from aten_marlin_pack.cases import cases


NAME = "routed_quantized_linear_marlin"
KEY = "infini.routed_quantized_linear@1:Marlin.out"


def generate(root, target):
    device, version = target["device"], target["torch"]
    if not all(isinstance(v, str) and v.strip() for v in (device, version)):
        raise ValueError("missing target or SDK version")
    if sys.byteorder != "little":
        raise ValueError("Marlin storage requires little-endian words")
    for part in ("providers", "include/marlin_pack", "contracts/functional", "suites/functional"):
        (root/part).mkdir(parents=True, exist_ok=False)
    shutil.copy(HERE/"provider-package.cmake", root)
    bind_target(root, device, version)
    shutil.copy(HERE/"linear.cc", root/"providers")
    shutil.copy(HERE/"rules.h", root/"include/marlin_pack")
    shutil.copy(HERE.parent/"aten_pack/dense.h", root/"include/marlin_pack")
    signature = []
    for name in ("input packed scales bias? input_scales? zeros? group_index? perm? "
                 "order groups count weights?").split():
        field = dict(read=name.rstrip("?"))
        if name.endswith("?"):
            field["optional"] = True
        signature.append(field)
    signature.append(dict(write="out"))
    attrs = [dict(name=k, default=v, type="int64_t")
             for k, v in dict(routes=1, block_rows=16, bits=4).items()]
    spec = dict(id="infini.routed_quantized_linear", version=1, overload="Marlin.out",
                cpp_name="RoutedQuantizedLinearMarlin", functional_name=NAME,
                signature=signature, attributes=attrs, dtypes=["float16","bfloat16","int32","int8","float32"],
                semantics="Block-routed linear with Marlin int32 tiles and column-permuted scales. "
                "Gather source by route / routes, add optional bias, multiply by optional route weights, "
                "sum repeated destinations in FP32. Nonlocal groups and padding are masked.",
                limits="Contiguous disjoint outputs. Little-endian packed W4/W8. "
                "Symmetric midpoint or packed integer zero points. Optional paired permutation and group "
                "indices for floating activations. INT8 activations require one group and FP32 row scales.",
                rule=dict(version=1, header="marlin_pack/rules.h",
                          symbol="infini::ops::rules::marlin_pack::validate"))
    path = root/"contracts/functional"/(NAME+".json")
    path.write_text(json.dumps(spec, indent=2)+"\n")
    read_contract(path)
    suite = dict(component=dict(format="tensor_cases"), contract=KEY, cases=list(cases()))
    (root/"suites/functional"/path.name).write_text(json.dumps(suite)+"\n")
    manifest = dict(device=device, torch=version, trial=True, generated={NAME: KEY}, unavailable={})
    (root/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dispatch", type=Path, required=True, help="target inventory from aten_pack/probe.py")
    parser.add_argument("--evidence", type=Path)
    args = parser.parse_args()
    generate(args.output, json.loads(args.dispatch.read_text()))
    if args.evidence:
        certify(args.output, json.loads(args.evidence.read_text()))
