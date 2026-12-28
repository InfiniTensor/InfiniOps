import ninetoothed
import ninetoothed.language as ntl

_BLOCK_N = 512

_DTYPES = ("float16", "bfloat16", "float32")

_CONFIGS = tuple(
    ((), {"dtype": getattr(ninetoothed, name)}, {}) for name in _DTYPES
)


def premake(dtype):
    def arrangement(x, out):
        return (
            x.tile((1, _BLOCK_N)),
            out.tile((1, _BLOCK_N)),
        )

    def application(x, out):
        xf = ntl.cast(x, ntl.float32)
        z = 0.7978845608028654 * (xf + 0.044715 * xf * xf * xf)
        out = ntl.cast(xf / (1.0 + ntl.exp(-2.0 * z)), out.dtype)  # noqa: F841

    tensors = (
        ninetoothed.Tensor(2, dtype=dtype),
        ninetoothed.Tensor(2, dtype=dtype),
    )
    return arrangement, application, tensors


def build(output_dir):
    variant_dir = output_dir / "gelu"
    variant_dir.mkdir(parents=True, exist_ok=True)
    ninetoothed.build(
        premake,
        _CONFIGS,
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_gelu",
        output_dir=variant_dir,
        lazy=False,
    )
