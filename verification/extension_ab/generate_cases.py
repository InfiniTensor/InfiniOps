"""Storage-domain tests for the installed AddV2 contract."""
import json
from pathlib import Path
import sys


def case(dtype):
    integer = "int" in dtype
    top = (1 << (int(dtype.split("int")[1]) - int(dtype.startswith("int")))) - 1 if integer else 4

    def tensor(a, b):
        result = dict(values=[a, b], shape=[2], dtype=dtype, atol=0)
        if integer:
            result["storage"] = "integer"
        return result

    out = tensor(0, 0)
    out["expected"] = {"count": 2, "fill": top, "updates": [[1, 3]]}
    return dict(name="exact_" + dtype, input=tensor(top - 1, 1), other=tensor(1, 2),
                out=out, attributes={})


contract = json.loads(Path(sys.argv[1]).read_text())
suite = dict(contract=f"{contract['id']}@{contract['version']}:{contract['overload']}",
             component=dict(header="infini/ops/testing/cpu_tensor_cases.h", device="cpu",
                            runner="testing::run_cpu_tensor_cases", fixture="testing::TensorCases",
                            format="tensor_cases"),
             cases=[case(dtype) for dtype in contract["dtypes"]])
Path(sys.argv[2]).write_text(json.dumps(suite))
