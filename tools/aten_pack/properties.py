"""Check numerical invariants of the upstream ATen kernels in an assembled pack.

This companion probe runs on one explicit device. Only the inspected ATen
overloads execute there. Residuals and statistical checks use CPU float64.
It does not replace dual-entry verification of the compiled InfiniOps SDK.
"""
import argparse
from contextlib import contextmanager, nullcontext
import hashlib
import json
import math
from pathlib import Path

import torch


# Match overloads, not merely contract spellings. Skip missing package entries
# explicitly and never substitute a different implementation for them.
_MATRIX = ("linalg_qr", "linalg_lu", "linalg_lu_factor", "linalg_svd", "linalg_svdvals", "linalg_lstsq")
_RANDOM = ("bernoulli", "multinomial", "normal.Tensor_float", "normal.Tensor_Tensor",
           "random.from", "random.to", "rrelu_with_noise_functional")
_OPS = _MATRIX + _RANDOM
_SAMPLES = 8192


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _operation(name):
    symbol, _, overload = name.partition(".")
    return getattr(getattr(torch.ops.aten, symbol), overload or "default")


def _host(result, dev):
    _require(result.device == dev, f"unexpected result device {result.device}")
    return result.detach().cpu().double()


def _residual(actual, expected):
    _require(actual.shape == expected.shape, "wrong matrix result shape")
    error = float((actual - expected).norm()) / max(float(expected.norm()), 1.)
    _require(math.isfinite(error) and error < 1e-4, f"relative residual {error}")
    return error


def _orthogonal(q):
    return _residual(q.T @ q, torch.eye(q.shape[1], dtype=torch.float64))


def _spectrum(s, x):
    _require(list(s.shape) == [x.shape[1]] and (s >= 0).all() and (s[:-1] >= s[1:]).all(),
             "singular values must descend and be nonnegative")
    # For three columns these invariants fix the characteristic polynomial.
    gram = x.T @ x
    values = s.square()
    return max(_residual(values.sum(), gram.trace()),
               _residual(values.square().sum(), (gram @ gram).trace()),
               _residual(values.prod(), gram.det()))


def matrix(name, dev):
    fn = _operation(name)
    # Distinct singular values and a nontrivial pivot. Do not prescribe the
    # signs of singular vectors or compare factors to a particular driver.
    x = torch.tensor([[1., 5., 1.25], [4., 1.5, -1.], [-.5, .75, 6.], [1., 1., 1.]], dtype=torch.float64)
    if name in ("linalg_lu", "linalg_lu_factor"):
        x = x[:3]
    a = x.float().to(dev)
    if name == "linalg_qr":
        q, r = (_host(t, dev) for t in fn(a, "reduced"))
        return dict(reconstruction=_residual(q @ r, x), orthogonality=_orthogonal(q),
                    triangular=_residual(r, r.triu()))
    if name == "linalg_lu":
        p, l, u = (_host(t, dev) for t in fn(a))
        _require(((p == 0) | (p == 1)).all(), "invalid LU permutation")
        return dict(reconstruction=_residual(p @ l @ u, x), permutation=_orthogonal(p),
                    lower=_residual(l, l.tril()), upper=_residual(u, u.triu()),
                    diagonal=_residual(l.diag(), torch.ones(len(l))))
    if name == "linalg_lu_factor":
        lu, pivots = fn(a)
        packed, swaps = _host(lu, dev), _host(pivots, dev)
        _require(list(swaps.shape) == [len(x)], "wrong pivot count")
        target = x.clone()
        for i, index in enumerate(swaps.tolist()):
            j = int(index) - 1
            _require(i <= j < len(x) and j + 1 == index, "invalid pivot")
            target[[i, j]] = target[[j, i]]
        return dict(reconstruction=_residual((packed.tril(-1) + torch.eye(len(x))) @ packed.triu(), target))
    if name == "linalg_svd":
        u, s, vh = (_host(t, dev) for t in fn(a, False))
        return dict(reconstruction=_residual((u * s) @ vh, x),
                    left_orthogonality=_orthogonal(u), right_orthogonality=_orthogonal(vh.T),
                    spectrum=_spectrum(s, x))
    if name == "linalg_svdvals":
        return dict(spectrum=_spectrum(_host(fn(a), dev), x))
    if name == "linalg_lstsq":
        expected = torch.tensor([[1.], [-2.], [.5]], dtype=torch.float64)
        b = x @ expected
        solution = _host(fn(a, b.float().to(dev), driver="gels")[0], dev)
        return dict(reconstruction=_residual(x @ solution, b), solution=_residual(solution, expected))
    raise ValueError(name)


@contextmanager
def _rng(dev):
    # Never use torch.manual_seed or seed_all on a shared accelerator host.
    if dev.type == "cpu":
        get, put = torch.get_rng_state, torch.set_rng_state
        seed = torch.random.default_generator.manual_seed
    else:
        backend = getattr(torch, dev.type)
        def get():
            return backend.get_rng_state(dev)
        def put(state):
            backend.set_rng_state(state, dev)
        seed = backend.manual_seed
    original = get().clone()
    try:
        seed(10937)
        yield get, put
    finally:
        put(original)
        _require(torch.equal(get(), original), "failed to restore RNG state")


def _random_inputs(name):
    x = torch.zeros(_SAMPLES, dtype=torch.float32)
    if name == "bernoulli":
        return (x + .375,)
    if name == "multinomial":
        return torch.tensor([.2, .3, .5], dtype=torch.float32), _SAMPLES, True
    if name == "normal.Tensor_float":
        return x + .5, 1.5
    if name == "normal.Tensor_Tensor":
        return x + .5, x + 1.5
    if name == "random.from":
        return x, 2, 7
    if name == "random.to":
        return x, 5
    if name == "rrelu_with_noise_functional":
        return x - 1., x, .125, .375, True
    raise ValueError(name)


def _distribution(name, values):
    y = values[0]
    _require(list(y.shape) == [_SAMPLES] and y.isfinite().all(), "invalid sample shape or value")
    if name.startswith("normal."):
        z = (y - .5) / 1.5
    elif name == "rrelu_with_noise_functional":
        _require(torch.equal(-y, values[1]), "inconsistent RReLU noise")
        _require(((-y >= .125) & (-y <= .375)).all(), "RReLU slope outside bounds")
        z = (-y - .25) * (math.sqrt(12.) / .25)
    else:
        if name == "bernoulli":
            expected = [.625, .375]
        elif name == "multinomial":
            expected = [.2, .3, .5]
        else:
            expected = [.2] * 5
            if name == "random.from":
                y = y - 2
        _require(((y == y.floor()) & (y >= 0) & (y < len(expected))).all(), "invalid category")
        observed = [float((y == k).double().mean()) for k in range(len(expected))]
        deviation = max(abs(p - q) / math.sqrt(p * (1 - p) / _SAMPLES) for p, q in zip(expected, observed))
        _require(deviation < 7., f"frequency deviation {deviation} standard errors")
        return dict(frequencies=observed, max_standard_errors=deviation)
    mean, variance = float(z.mean()), float(z.var())
    _require(abs(mean) < 7. / math.sqrt(_SAMPLES), f"unexpected normalized mean {mean}")
    _require(abs(variance - 1.) < 7. * math.sqrt(2. / (_SAMPLES - 1)), f"unexpected variance {variance}")
    return dict(normalized_mean=mean, normalized_variance=variance)


def sampling(name, dev):
    fn = _operation(name)
    args = [a.to(dev) if isinstance(a, torch.Tensor) else a for a in _random_inputs(name)]

    def draw():
        result = fn(*args)
        return [_host(v, dev) for v in (result if isinstance(result, tuple) else (result,))]

    with _rng(dev) as (get, put):
        before = get().clone()
        # Rejected schema inputs must not enter a kernel or consume entropy.
        try:
            fn("invalid_tensor", *args[1:])
        except (RuntimeError, ValueError, TypeError):
            pass
        else:
            raise ValueError("invalid tensor accepted")
        _require(torch.equal(before, get()), "RNG advanced on argument rejection")
        first = draw()
        after = get().clone()
        _require(not torch.equal(before, after), "RNG did not advance")
        put(before)
        replay = draw()
        _require(len(first) == len(replay) and all(torch.equal(x, y) for x, y in zip(first, replay))
                 and torch.equal(after, get()), "RNG replay failed")
        return dict(samples=_SAMPLES, rejection_preserved=True, state_advanced=True,
                    replay=True, **_distribution(name, first))


def _selection(packages, target):
    selected, sources = {}, {}
    for path in packages:
        raw = (path / "manifest.json").read_bytes()
        manifest = json.loads(raw)
        _require(manifest["device"] == target, "different target device")
        _require(manifest["torch"] == str(torch.__version__), "different Torch version")
        sources[path.name] = hashlib.sha256(raw).hexdigest()
        # VJPs identify their upstream forward schema as well. They need
        # separate gradient checks and do not count as forward bindings.
        derivatives = set(manifest.get("vjp", []))
        for key, schema in manifest["generated"].items():
            if key in derivatives:
                continue
            name = schema.split("(", 1)[0].removeprefix("aten::")
            if name in _OPS:
                _require(name not in selected, f"duplicate {name} in packs")
                selected[name] = key
    return selected, sources


def run(device, packages):
    if device.startswith("npu"):
        import torch_npu  # noqa: F401
    if device.startswith("mlu"):
        import torch_mlu  # noqa: F401
    dev = torch.device(device)
    _require(dev.type == "cpu" or (dev.index is not None and packages), "provide an explicit device and packs")
    target = {"npu": "ascend", "mlu": "cambricon"}.get(dev.type, dev.type)
    if dev.type == "cuda":
        target = ("metax" if "metax" in torch.__version__ or getattr(torch.version, "maca", None)
                  else "hygon" if torch.version.hip or getattr(torch.version, "dtk", None)
                  else "nvidia")
    selected, sources = _selection(packages, target) if packages else ({k: k for k in _OPS}, {})
    _require(selected, "no applicable property checks")
    backend = getattr(torch, dev.type)
    if dev.type != "cpu":
        backend.set_device(dev)
    stream = backend.stream(backend.Stream()) if dev.type != "cpu" else nullcontext()
    results = []
    with torch.no_grad(), stream:
        for name, key in sorted(selected.items()):
            try:
                metrics = (matrix if name in _MATRIX else sampling)(name, dev)
                results.append(dict(key=key, schema=name, status="pass", metrics=metrics))
            except (RuntimeError, ValueError, TypeError, AttributeError, NotImplementedError) as exc:
                results.append(dict(key=key, schema=name, status="fail", reason=str(exc)))
            print(name, results[-1]["status"], results[-1].get("reason", ""), flush=True)
    return dict(torch=str(torch.__version__), device=str(dev), manifests=sources,
                missing_from_packages=sorted(set(_OPS) - selected.keys()), results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--packages", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = run(args.device, args.packages)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
    raise SystemExit(int(any(row["status"] != "pass" for row in report["results"])))
