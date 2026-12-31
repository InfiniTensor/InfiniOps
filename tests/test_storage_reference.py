"""Differential test for signed source-relative storage views. No device kernels."""

import itertools
import os
from pathlib import Path
import random
import subprocess
import sys


def cases():
    yield 1, 0, [], []
    yield 2, 0, [1], [1]
    for delta, sizes, strides in [
        (0, [], []), (-3, [2, 3], []), (-1, [2, 0, 3], []),
        (1, [3, 2], [0, 1]), (4, [3, 2], [1, 1]), (0, [2, 3], [1, 4]),
        (2, [3, 0, 2], []), (61, [0], []), (1, [1] * 12, []),
        (-4, [1], [1]), (0, [-1], []), (0, [2], [-1]), (0, [3], [2, 1])
    ]:
        yield 0, delta, sizes, strides
    rng = random.Random(123)
    for _ in range(64):
        sizes = [rng.randrange(4) for _ in range(rng.randrange(1, 5))]
        strides = [rng.randrange(6) for _ in sizes]
        yield 0, rng.randrange(-3, 10), sizes, strides


def main(runner):
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        print("storage differential test requires the optional Torch SDK")
        return 77

    dtypes = (torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.int32, torch.int64)
    request = []
    expected = []
    for (type_id, dtype), (direct, delta, sizes, strides) in itertools.product(enumerate(dtypes), cases()):
        request.append(" ".join(map(str, [type_id, int(direct), delta, len(sizes),
                                         *sizes, len(strides), *strides])))
        target = torch.empty(1, dtype=dtype)
        width = target.element_size()
        data = torch.arange(64, dtype=torch.uint8).repeat_interleave(width).view(dtype)
        source = data.as_strided((3, 4), (1, 5) if direct else (4, 1), 3)
        try:
            if direct == 1:
                result = torch.ops.aten.set_.source_Tensor(target, source)
            else:
                result = torch.ops.aten.set_.source_Tensor_storage_offset(
                    target, source, delta, sizes, strides)
        except RuntimeError:
            expected.append("reject")
            continue
        if result is not target or result.untyped_storage().data_ptr() != data.untyped_storage().data_ptr():
            raise AssertionError("ATen did not retain the source storage")
        tags = result.flatten().clone(memory_format=torch.contiguous_format).view(torch.uint8)[::width].tolist()
        expected.append(" ".join(map(str, [result.storage_offset(), result.ndim, *result.shape,
                                          *result.stride(), *tags])))

    env = os.environ.copy()
    if sys.platform == "darwin":
        # System Python strips DYLD_* when launched. RT may depend on the
        # OpenMP runtime distributed with Torch.
        env.setdefault("DYLD_FALLBACK_LIBRARY_PATH", str(Path(torch.__file__).parent / "lib"))
    proc = subprocess.run([runner, "--reference"], text=True, stdout=subprocess.PIPE, env=env,
                          input="\n".join(request) + "\n", check=True)
    actual = proc.stdout.splitlines()
    if len(actual) != len(expected):
        raise AssertionError(f"{len(actual)} results for {len(expected)} cases")
    for case, ref, got in zip(request, expected, actual):
        if ref != got:
            raise AssertionError(f"input {case!r}, ATen {ref!r}, RT {got!r}")
    rejected = expected.count("reject")
    print(f"Torch {torch.__version__}, {len(dtypes)} dtypes, "
          f"{len(expected) - rejected} aliases, {rejected} expected rejections")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
