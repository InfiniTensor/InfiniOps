import itertools

import ninetoothed
import ninetoothed.language as ntl

_BLOCK_SIZE = 1024

_DTYPES = ("float32", "float16", "bfloat16")

_DEFAULT_NDIMS = (2, 3, 4)


# SiluAndMul = silu(gate) * up, where a caller passes one [..., 2H] tensor whose
# first H columns are `gate` and last H columns are `up`.
# The C++ wrapper slices the tensor into two pointer-offset views (gate/up) and
# passes them as separate public tensors, the same idiom as
# `fused_qk_rms_norm` (which slices q into q0/q1). Keeping the slicing in the
# wrapper keeps the kernel ABI free of any hidden source/strides dependency.
def premake(ndim, dtype=None, block_size=None):
    if block_size is None:
        raise ValueError("SiluAndMul requires an explicit block size")

    tile_shape = (1,) * (ndim - 1) + (block_size,)

    def arrangement_(gate, up, output):
        return (
            gate.tile(tile_shape),
            up.tile(tile_shape),
            output.tile(tile_shape),
        )

    def application(gate, up, output):
        gate_f32 = ntl.cast(gate, ntl.float32)
        up_f32 = ntl.cast(up, ntl.float32)
        sigmoid = 1.0 / (1.0 + ntl.exp(-gate_f32))
        output = ntl.cast(gate_f32 * sigmoid * up_f32, output.dtype)  # noqa: F841

    return (
        arrangement_,
        application,
        (
            ninetoothed.Tensor(ndim, other=0, dtype=dtype),
            ninetoothed.Tensor(ndim, other=0, dtype=dtype),
            ninetoothed.Tensor(ndim, dtype=dtype),
        ),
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
    variant_dir = output_dir / "silu_and_mul"
    variant_dir.mkdir(parents=True, exist_ok=True)
    ninetoothed.build(
        premake,
        _CONFIGS,
        meta_parameters=("block_size",),
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_silu_and_mul",
        output_dir=variant_dir,
        lazy=False,
    )
