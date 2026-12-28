"""Collect dispatcher registrations without launching kernels on shared devices."""
import argparse
import importlib
import json
from pathlib import Path
import torch


def probe(device, *, layouts=False):
    if device in ("ascend", "cambricon"):
        importlib.import_module({"ascend": "torch_npu", "cambricon": "torch_mlu"}[device])
        keys = ("PrivateUse1",)
    else:
        keys = ("CPU" if device == "cpu" else "CUDA", "CompositeExplicitAutograd",
                "CompositeImplicitAutograd", "CompositeExplicitAutogradNonFunctional")
    # Keep sparse keys separate. A sparse kernel never qualifies a dense call.
    sparse = {}
    layout_keys = ("Sparse" + keys[0], "SparseCsr" + keys[0]) if layouts else ()
    registrations = {}
    for op in torch._C._jit_get_all_schemas():
        if not op.name.startswith("aten::"):
            continue
        name = op.name + ("." + op.overload_name if op.overload_name else "")
        found = []
        for key in keys:
            try:
                if torch._C._dispatch_has_kernel_for_dispatch_key(name, key):
                    found.append(key)
            except RuntimeError:
                continue  # Not all JIT schemas belong to the dispatcher.
        if found:
            registrations[str(op)] = found
        for key in layout_keys:
            try:
                if torch._C._dispatch_has_kernel_for_dispatch_key(name, key):
                    sparse.setdefault(str(op), []).append(key)
            except RuntimeError:
                continue
    result = dict(device=device, torch=torch.__version__, registrations=registrations)
    if layouts:
        result["layout_registrations"] = sparse
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cpu", "nvidia", "metax", "hygon", "ascend", "cambricon"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--layouts", action="store_true", help="probe sparse dispatch keys separately")
    args = parser.parse_args()
    args.output.write_text(json.dumps(probe(args.device, layouts=args.layouts), sort_keys=True, indent=2))
