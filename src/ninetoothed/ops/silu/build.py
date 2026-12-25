import itertools

import ninetoothed
import ntops

_BLOCK_SIZE = 1024

_DTYPES = ("float32", "float16", "bfloat16")

_DEFAULT_NDIMS = (2, 3, 4)

# SwiGLU path of text LLMs (Qwen3-Next-80B-A3B / Qwen3.8-27B): the MLP
# activation runs elementwise, so the op is configuration-only on top of the
# ntops `silu` premake, same route as the upstream `rms_norm` provider.
_CONFIGS = tuple(
    (
        (),
        {
            "ndim": ndim,
            "dtype": dtype,
            "block_size": _BLOCK_SIZE,
        },
        {},
    )
    for ndim, dtype in itertools.product(
        _DEFAULT_NDIMS,
        (getattr(ninetoothed, name) for name in _DTYPES),
    )
)


def build(output_dir):
    variant_dir = output_dir / "silu"
    variant_dir.mkdir(parents=True, exist_ok=True)
    ninetoothed.build(
        ntops.kernels.silu.premake,
        _CONFIGS,
        meta_parameters=("block_size",),
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_silu",
        output_dir=variant_dir,
        lazy=False,
    )
