"""Render shared fixtures for an installed SDK and the selected test transport."""

import json
from pathlib import Path
import sys


def emit_fixture_call(spec, case, component):
    from generate_suites import attribute_literal, dimensions, numbers

    tensors = spec["tensors"]
    if (not tensors or tensors[-1]["access"] != "write" or
            any(tensor["access"] != "read" for tensor in tensors[:-1]) or
            any(tensor.get("list") or tensor.get("optional") for tensor in tensors)):
        raise ValueError("fixture-only rendering requires fixed inputs followed by one output")
    views = [case[tensor["name"]] for tensor in tensors]
    fields = [numbers(view["values"]) for view in views] + [numbers(views[-1]["expected"])]
    fields += [dimensions(view["shape"]) for view in views]
    fields += [dimensions(view.get("strides", [])) for view in views]
    fixture = ", ".join(fields)
    args = [attribute_literal(attr["type"], case["attributes"].get(attr["name"], attr["default"]))
            for attr in spec["attributes"]]
    parameters = ", ".join([f"{component['fixture']}{{{fixture}}}", *args, "invoke"])
    return f"    {component['runner']}({parameters});"


def generate(tools, declaration, suite, output, runner, device="nvidia", *, fixture_calls=False):
    # An installed SDK only ships expanded JSON. Resolve recipes exclusively
    # against this checkout, even when comparing with an older installed SDK.
    root = Path(__file__).resolve().parents[2]
    local = (root / "suites") in suite.resolve().parents
    sys.path.insert(0, str(root / "tools") if local else tools)
    from generate_suites import check_component, emit_component_case

    from generate_contracts import read_contract
    spec = read_contract(declaration)
    if local:
        from generate_suites import read_suite
        data = read_suite(suite)
    else:
        data = json.loads(suite.read_text(encoding="utf-8"))
        if "generator" in data:
            raise ValueError("external suites must contain expanded cases")
    key = f"{spec['id']}@{spec['version']}:{spec['overload']}"
    component = {**data["component"], "device": device, "runner": runner}
    check_component(component)
    if data["contract"] != key or not data["cases"]:
        raise ValueError(f"Expected shared cases for {key}")
    render = emit_fixture_call if fixture_calls else emit_component_case
    lines = [render(spec, case, component) for case in data["cases"]]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    args = sys.argv[5:]
    fixture_calls = bool(args and args[-1] == "--fixture-calls")
    if fixture_calls:
        args.pop()
    generate(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]),
             *args, fixture_calls=fixture_calls)
