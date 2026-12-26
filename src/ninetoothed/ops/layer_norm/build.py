import itertools

import ninetoothed
import ntops

_BLOCK_SIZES = (256, 512)

_DTYPES = ("float32", "float16", "bfloat16")

_DEFAULT_NDIMS = (2, 3, 4)


# NOTE(verify-on-gpu): the upstream `ntops.kernels.layer_norm` premake is
# adapted in two ways, both required by the C++ export path
# (`ninetoothed.backends.materializers.cpp`):
# 1. `normalized_shape` is fixed to one trailing normalized dim inside the
#    wrapper instead of being passed as a build configuration, because
#    configuration values must be scalars or dtype strings for a C++
#    dispatcher to be generated.
# 2. `num_normalized_elements` is replaced with a runtime int64 scalar (the
#    same treatment as `rms_norm`): the upstream premake bakes it as a
#    constexpr tensor without a static dtype, which the C++ export rejects
#    ("requires statically known scalar dtypes"). With a runtime scalar the
#    kernel is also generic over the normalized width.
def premake(ndim, dtype=None, block_size=None):
    arrangement_, application, tensors = ntops.kernels.layer_norm.premake(
        ndim,
        normalized_shape=(1,),
        dtype=dtype,
        block_size=block_size,
    )
    tensors = tuple(tensors[:-1]) + (ninetoothed.Tensor(0, dtype=ninetoothed.int64),)
    return arrangement_, application, tensors


_CONFIGS = tuple(
    (
        (),
        {
            "ndim": ndim,
            "dtype": dtype,
            "block_size": block_size,
        },
        {},
    )
    for ndim, dtype, block_size in itertools.product(
        _DEFAULT_NDIMS,
        (getattr(ninetoothed, name) for name in _DTYPES),
        _BLOCK_SIZES,
    )
)


def build(output_dir):
    variant_dir = output_dir / "layer_norm"
    variant_dir.mkdir(parents=True, exist_ok=True)
    ninetoothed.build(
        premake,
        _CONFIGS,
        meta_parameters=("block_size",),
        caller="cuda",
        kernel_name="infini_ops_ninetoothed_layer_norm",
        output_dir=variant_dir,
        lazy=False,
    )
