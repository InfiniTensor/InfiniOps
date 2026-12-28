import ninetoothed
import ninetoothed.language as ntl

_BLOCK_N = 512

_DTYPES = ("float16", "bfloat16", "float32")

_CONFIGS = tuple(
    ((), {"dtype": getattr(ninetoothed, name)}, {}) for name in _DTYPES
)


def premake(dtype):
    def arrangement(gate, up, out):
        return (
            gate.tile((1, _BLOCK_N)),
            up.tile((1, _BLOCK_N)),
            out.tile((1, _BLOCK_N)),
        )

    def application(gate, up, out):
        g = ntl.cast(gate, ntl.float32)
        u = ntl.cast(up, ntl.float32)
        out = ntl.cast((g / (1.0 + ntl.exp(-g))) * u, out.dtype)  # noqa: F841

    tensors = (
        ninetoothed.Tensor(2, dtype=dtype),
        ninetoothed.Tensor(2, dtype=dtype),
        ninetoothed.Tensor(2, dtype=dtype),
    )
    return arrangement, application, tensors


def build(output_dir):
    variant_dir = output_dir / "silu_and_mul"
    variant_dir.mkdir(parents=True, exist_ok=True)
    ninetoothed.build(
        premake,
        _CONFIGS,
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_silu_and_mul",
        output_dir=variant_dir,
        lazy=False,
    )
