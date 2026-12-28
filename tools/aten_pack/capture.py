"""Collect small CPU-only OpInfo samples for replay on a reference SDK."""
import argparse
import itertools
import json
import random
import sys
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import aten_catalog
from aten_pack import fixtures


class Observe(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.samples = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        schema = str(func._schema)
        if not schema.startswith("aten::") or len(self.samples.get(schema, [])) >= 4:
            return func(*args, **kwargs)
        try:
            inputs = [fixtures._encode(args), fixtures._encode(kwargs)]
        except (ValueError, RuntimeError, TypeError):
            return func(*args, **kwargs)
        result = func(*args, **kwargs)
        try:
            row = [inputs, fixtures._encode(result)]
            if len(json.dumps(row, allow_nan=False)) < 42000:
                group = self.samples.setdefault(schema, [])
                if row not in group:
                    group.append(row)
        except (ValueError, RuntimeError, TypeError):
            pass  # Unrepresentable outputs aren't candidates for dense replay.
        return result


def collect():
    from torch.testing._internal.common_methods_invocations import op_db

    torch.manual_seed(123)
    random.seed(123)
    torch.set_num_threads(1)
    observer = Observe()
    failures = {}
    for op in op_db:
        for grad in (False, True):
            try:
                dtypes = op.supported_dtypes("cpu")
                order = (torch.float32, torch.int64, torch.bool, torch.float64)
                dtype = next(dt for dt in order if dt in dtypes)
                samples = op.sample_inputs("cpu", dtype, requires_grad=grad)
                for sample in itertools.islice(samples, 5):
                    try:
                        with observer:
                            result = op(sample.input, *sample.args, **sample.kwargs)
                            if grad:
                                outputs = [t for t in torch.utils._pytree.tree_leaves(result)
                                           if isinstance(t, torch.Tensor) and t.requires_grad and not t.is_complex()]
                                if outputs:
                                    sum(t.sum() for t in outputs).backward()
                    except Exception as exc:
                        failures[op.name] = str(exc)[:160]
            except Exception as exc:
                failures[op.name] = str(exc)[:160]
    return observer.samples, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    samples, failures = collect()
    torch.use_deterministic_algorithms(True)
    schemas = [str(op) for op in torch._C._jit_get_all_schemas()]
    existing = {f.stem for f in Path(__file__).resolve().parents[2].glob("contracts/*/*.json")}
    mapping = aten_catalog.select(schemas, existing)
    supplemental = fixtures.generate(mapping)
    for key, obj in (("observed", samples), ("authored", supplemental), ("skips", failures)):
        (args.directory / f"{key}.json").write_text(json.dumps(obj, allow_nan=False))
    print(torch.__version__, len(samples), len(supplemental), len(failures))


if __name__ == "__main__":
    main()
