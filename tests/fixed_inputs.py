"""Private frozen-input fixture shared by compatibility and generator tests."""
from functools import lru_cache
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "legacy/tools"))


def has_fixed_profile():
    # Tensor uses the same public declarations even in source distributions
    # that deliberately omit the fixed LM implementation packages.
    return all((ROOT / name).is_dir() for name in (
        "legacy/frozen/infiniops-1ca4777", "profiles/infini_lm", "legacy/lm/mappings",
        "providers/nvidia", "providers/common/cuda_style", "providers/cpu/native",
    ))


@lru_cache(maxsize=1)
def _fixture():
    from verify_native_inputs import stage
    directory = tempfile.TemporaryDirectory()
    stage(ROOT, Path(directory.name), ROOT / "legacy/frozen/infiniops-1ca4777",
          ROOT / "profiles/infini_lm/inputs/stack.lock.json")
    return directory


def fixed_inputs():
    return Path(_fixture().name)
