import itertools

import ninetoothed
import ninetoothed.language as ntl

from ntops.kernels.reduction import arrangement as _reduction_arrangement

_BLOCK_SIZE = 2048  # covers the SigLIP hidden size (1152) in a single tail tile

_DTYPES = ("float32", "float16", "bfloat16")

_DEFAULT_NDIMS = (2, 3, 4)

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


def premake(ndim, dtype=None, block_size=None):
    if block_size is None:
        raise ValueError("FusedAddLayerNorm requires an explicit block size")

    # NOTE(verify-on-gpu): the arrangement reuses the ntops reduction layout
    # (the same one `ntops.kernels.layer_norm` uses) instead of the single-tile
    # layout of `fused_add_rms_norm`: the application subtracts a mean, so
    # out-of-bounds lanes must be masked before accumulating the variance (the
    # RMS variant has no mean subtraction and can skip the mask). The reduction
    # layout also keeps the op correct for normalized widths larger than the
    # block size.
    dims = (-1,)

    def arrangement_(
        input, residual, weight, bias, has_bias, eps, num_normalized_elements
    ):
        arranged = _reduction_arrangement(
            input, residual, weight, bias, dim=dims, block_size=block_size
        )
        return (*arranged, has_bias, eps, num_normalized_elements)

    def application(
        input, residual, weight, bias, has_bias, eps, num_normalized_elements
    ):
        _mean = ntl.zeros(input.dtype.shape, dtype=ntl.float32)

        # NOTE(verify-on-gpu): the rounded residual sum is recomputed locally in
        # the mean/variance passes and only *written* once, in the final pass.
        # Writing `residual[i] = rounded_sum` in the first pass made the
        # lowering duplicate that store into the later passes, which then read
        # the already-updated residual (i.e. a double add). Recomputing keeps
        # the value identical (same fp32 add, same rounding) with no
        # read-after-write dependency.
        for i in range(input.shape[0]):
            rounded_sum = ntl.cast(
                ntl.cast(input[i], ntl.float32) + ntl.cast(residual[i], ntl.float32),
                residual.dtype,
            )
            _mean += ntl.cast(rounded_sum, ntl.float32)

        mean = ntl.sum(_mean, 0) / num_normalized_elements

        _var = ntl.zeros(input.dtype.shape, dtype=ntl.float32)

        for i in range(input.shape[0]):
            rounded = ntl.cast(
                ntl.cast(input[i], ntl.float32) + ntl.cast(residual[i], ntl.float32),
                residual.dtype,
            )
            diff = ntl.cast(rounded, ntl.float32) - mean
            diff = ntl.where(
                residual[i].offsets(-1) < residual.source.shape[-1], diff, 0
            )
            _var += diff * diff

        var = ntl.sum(_var, 0) / num_normalized_elements

        std = ntl.sqrt(var + eps)

        bias_multiplier = ntl.cast(has_bias, ntl.float32)

        for i in range(input.shape[0]):
            rounded = ntl.cast(
                ntl.cast(input[i], ntl.float32) + ntl.cast(residual[i], ntl.float32),
                residual.dtype,
            )
            residual[i] = rounded
            normalized = (ntl.cast(rounded, ntl.float32) - mean) / std
            input[i] = ntl.cast(
                normalized * ntl.cast(weight[i], ntl.float32)
                + bias_multiplier * ntl.cast(bias[i], ntl.float32),
                input.dtype,
            )

    return (
        arrangement_,
        application,
        (
            ninetoothed.Tensor(ndim, other=0, dtype=dtype),
            ninetoothed.Tensor(ndim, other=0, dtype=dtype),
            ninetoothed.Tensor(ndim, dtype=dtype),
            ninetoothed.Tensor(ndim, dtype=dtype),
            ninetoothed.Tensor(0, dtype=ninetoothed.int32),
            ninetoothed.Tensor(0, dtype=ninetoothed.float64),
            ninetoothed.Tensor(0, dtype=ninetoothed.int64),
        ),
    )


def build(output_dir):
    variant_dir = output_dir / "fused_add_layer_norm"
    variant_dir.mkdir(parents=True, exist_ok=True)
    ninetoothed.build(
        premake,
        _CONFIGS,
        meta_parameters=("block_size",),
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_fused_add_layer_norm",
        output_dir=variant_dir,
        lazy=False,
    )
