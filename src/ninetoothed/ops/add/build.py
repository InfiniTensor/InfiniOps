import ninetoothed
import ninetoothed.language as ntl

_BLOCK_N = 512

_DTYPES = ("float16", "bfloat16")

_CONFIGS = tuple(
    ((), {"dtype": getattr(ninetoothed, name)}, {}) for name in _DTYPES
)


def premake(dtype):
    def arrangement(x, y, out):
        # Contiguous inputs use (1, numel) with row stride 0.
        # Suffix-contiguous broadcasts use (M, N) with broadcast row stride 0.
        return (
            x.tile((1, _BLOCK_N)),
            y.tile((1, _BLOCK_N)),
            out.tile((1, _BLOCK_N)),
        )

    def application(x, y, out):
        out = ntl.cast(  # noqa: F841
            ntl.cast(x, ntl.float32) + ntl.cast(y, ntl.float32), out.dtype
        )

    tensors = (
        ninetoothed.Tensor(2, dtype=dtype),
        ninetoothed.Tensor(2, dtype=dtype),
        ninetoothed.Tensor(2, dtype=dtype),
    )
    return arrangement, application, tensors


def build(output_dir):
    variant_dir = output_dir / "add"
    variant_dir.mkdir(parents=True, exist_ok=True)
    ninetoothed.build(
        premake,
        _CONFIGS,
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_add",
        output_dir=variant_dir,
        lazy=False,
    )
