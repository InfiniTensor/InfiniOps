import functools
import itertools

import ninetoothed
import ntops

_BLOCK_SIZE = 1024

_DTYPES = ("float32", "float16", "bfloat16")

_DEFAULT_NDIMS = (2, 3, 4)

# NOTE(verify-on-gpu): `approximate` is bound via functools.partial instead of
# being passed as a build configuration: the C++ export path
# (`ninetoothed.backends.materializers.cpp._configuration_value`) only accepts
# scalar, dtype-string, or None configuration values, so the two GELU variants
# are split into separate kernels (`..._gelu` for the erf variant, matching the
# "none" approximation, and `..._gelu_tanh` for the tanh variant, aligned with
# HF `gelu_pytorch_tanh`).
_premake_erf = functools.partial(ntops.kernels.gelu.premake, approximate="none")
_premake_tanh = functools.partial(
    ntops.kernels.gelu.premake, approximate="tanh"
)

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
    for premake, op_name in (
        (_premake_erf, "gelu"),
        (_premake_tanh, "gelu_tanh"),
    ):
        variant_dir = output_dir / op_name
        variant_dir.mkdir(parents=True, exist_ok=True)
        ninetoothed.build(
            premake,
            _CONFIGS,
            meta_parameters=("block_size",),
            caller="cuda",
            kernel_name=f"infini_ops_ninetoothed_{op_name}",
            output_dir=variant_dir,
            lazy=False,
        )
