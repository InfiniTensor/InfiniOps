"""Run the next MaxDim provider and pinned pool with CPU stand-ins for CANN."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rt", type=Path, help="InfiniRT source checkout")
    args = parser.parse_args()
    rt = args.rt.resolve() / "src"
    common = ROOT / "providers/ascend/aclnn/common"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        subprocess.run([sys.executable, "-B", ROOT / "tools/generate_contracts.py",
                        "--contract", ROOT / "contracts/reduction/max_dim.json",
                        "--output", path / "infini/ops/contracts"], check=True)
        # Only TensorView and its metadata are needed. No runtime backend or driver.
        (path / "infini/rt.h").write_text("#include <tensor_view.h>\n")
        native = path / "native/ascend"
        native.mkdir(parents=True)
        (native / "workspace_pool_.h").write_text('#include "workspace_pool_pinned.h"\n')
        (native / "common.h").write_text('#include "fake_acl.h"\n')
        (path / "aclnnop").mkdir()
        for op in ("copy", "eq_scalar", "masked_fill_scalar", "max_dim", "gather"):
            (path / f"aclnnop/aclnn_{op}.h").write_text('#include "fake_acl.h"\n')
        includes = [path, HERE, HERE.parent / "ascend_workspace/fake",
                    common, ROOT / "include", rt]
        exe = path / "max_dim"
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O2",
                        *(f"-I{d}" for d in includes), HERE / "host.cc",
                        ROOT / "src/runtime.cc", rt / "tensor_view.cc", "-o", exe], check=True)
        subprocess.run([exe], check=True)


if __name__ == "__main__":
    main()
