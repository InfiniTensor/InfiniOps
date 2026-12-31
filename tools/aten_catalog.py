"""Build an inventory of distinct ATen tensor operations, not an execution allowlist.

Inputs are str(FunctionSchema) records from the target runtime. Keep the exact
schema (including defaults, aliases and overload) so the consumer can validate it.
Only reviewed overloads with distinct data operands or semantics split a family.
An out destination, mutation, dtype, device or extra default is never a new op.
"""

import re


def _words(text):
    return frozenset(text.split())


# Pure aliases, superseded front ends and backend spellings. They must not
# reappear even if the preferred spelling is missing in a particular release.
_ALIASES = _words("""
    absolute negative fix clip concat concatenate divide multiply subtract
    greater greater_equal less less_equal not_equal arccos arccosh arcsin arcsinh
    arctan arctanh arctan2 argwhere chain_matmul det ger inverse linalg_matmul
    matrix_exp matrix_power moveaxis pinverse row_stack slogdet swapaxes swapdims
    trapz true_divide positive broadcast_to adjoint native_channel_shuffle
    special_digamma special_psi special_erf special_erfc special_erfinv special_exp2
    special_expit special_expm1 special_gammainc special_gammaincc special_gammaln
    special_i0 special_log1p special_log_softmax special_logit special_logsumexp
    special_modified_bessel_i0 special_modified_bessel_i1 special_multigammaln
    special_polygamma special_round special_sinc special_softmax special_xlogy
    _aminmax _adaptive_avg_pool2d _adaptive_avg_pool3d _adaptive_avg_pool3d_backward
    _cdist_forward _cholesky_solve_helper _coalesce _conj _conj_physical
    _convolution _copy_from _embedding_bag _embedding_bag_forward_only
    _grad_sum_to_size _index_put_impl _indices _is_all_true _is_any_true
    _linalg_eigh _linalg_eigvals _linalg_svd _log_softmax _logcumsumexp
    _pdist_forward _pin_memory _prelu_kernel _softmax _stack _to_dense _to_sparse
    _to_sparse_bsc _to_sparse_bsr _to_sparse_csc _to_sparse_csr _values
    _weight_norm_differentiable_backward _unique _foreach_clamp_max _foreach_clamp_min
    _native_batch_norm_legit _native_batch_norm_legit_no_training
    _batch_norm_with_update _pad_enum split_with_sizes
    convolution_overrideable convolution_backward_overrideable
    native_norm norm orgqr lu_solve qr svd triangular_solve dist_backward
    native_batch_norm_backward infinitely_differentiable_gelu_backward
    nested_to_padded_tensor normal_functional nonzero_numpy
    cholesky cross linalg_diagonal _lu_with_info
    _fused_moving_avg_obs_fq_helper _thnn_fused_lstm_cell_backward_impl
""")

# Framework bookkeeping, tests, uninitialised storage, invalidation, unsafe
# aliases and device-specific implementations of already counted operators.
_EXCLUDE_PREFIXES = (
    "_test",
    "_unsafe",
    "unsafe_",
    "_functional_",
    "_cast_",
    "_autocast_",
    "cudnn_",
    "_cudnn_",
    "miopen_",
    "_mps_",
    "mps_",
    "_mkldnn_",
    "mkldnn_",
    "fbgemm_",
    "_nnpack_",
    "_triton_",
    "_slow_conv",
    "slow_conv",
    "__upsample",
    "_grid_sampler_2d_cpu_fallback",
    "empty",
    "new_empty",
    "_empty_",
    "align_",
)
_EXCLUDE = _words("""
    _foobar _add_batch_dim _remove_batch_dim _make_dep_token _fw_primal _make_dual
    _unpack_dual _lazy_clone _list_to_tensor _new_zeros_with_same_feature_meta
    _reshape_alias _resize_output _ncf_view _ncf_unsqueeze _nested_get_jagged_dummy
    _convert_weight_to_int4pack_for_cpu _weight_int4pack_mm_for_cpu _to_cpu
    _scaled_dot_product_attention_math_for_mps _scaled_dot_product_cudnn_attention
    _scaled_dot_product_cudnn_attention_backward _scaled_dot_product_flash_attention_for_cpu
    _scaled_dot_product_flash_attention_for_cpu_backward
    _scaled_dot_product_fused_attention_overrideable
    _scaled_dot_product_fused_attention_overrideable_backward
    _batch_norm_impl_index _batch_norm_impl_index_backward _efficientzerotensor
    alias as_tensor chalf cpu cuda data detach dict from_file get_gradients grad
    _lstm_mps _copy_from_and_resize copy_sparse_to_sparse _coalesced sorted rrelu_with_noise
    _nested_get_max_seqlen _nested_get_min_seqlen _nested_tensor_size
    _nested_compute_contiguous_strides_offsets _nested_tensor_storage_offsets
    _nested_tensor_strides _nested_get_lengths _nested_get_offsets _shape_as_tensor
    sparse_resize sparse_resize_and_clear q_per_channel_scales q_per_channel_zero_points
    lift lift_fresh list local_value lstm_mps_backward new_full new_ones new_zeros
    pin_memory refine_names rename resize resize_as resize_as_sparse set tensor
    thnn_conv2d to to_mkldnn to_mkldnn_backward type_as zero
""")

# Equivalence against public InfiniOps contracts whose names differ from ATen.
_EXISTING = {
    "addcdiv": "addcdiv_scalar",
    "addcmul": "addcmul_scalar",
    "constant_pad_nd": "pad_constant",
    "mse_loss": "mse",
    "isinf": "is_inf",
    "isnan": "is_nan",
    # gather_axis inserts the entire index shape (ONNX Gather). ATen gather
    # writes one value per index with equal input and index ranks.
    "sort": "stable_sort",
    "flip": "flip_axis",
    "upsample_bilinear2d": "resize_bilinear2d",
    "batch_norm": "batch_norm_inference",
    "native_batch_norm": "batch_norm_training",
    "native_layer_norm": "layer_norm_training",
    "native_layer_norm_backward": "layer_norm_backward",
    "fused_rms_norm": "rms_norm_with_stats",
    "fused_rms_norm_backward": "rms_norm_backward",
    "softmax_backward_data": "softmax_backward",
    "int_mm": "i8_gemm",
    "mm": "matmul",
    "bmm": "matmul",
    "mv": "matmul",
    "div": "div_tensor",
    "sub": "sub_integer",
    "sub_scalar": "sub_int64_scalar",
    "logical_and": "bool_and",
    "logical_or": "bool_or",
}

_RENAME = {
    "_ctc_loss": "ctc_loss_with_log_alpha",
    "_linalg_det": "linalg_det_with_lu",
    "_linalg_slogdet": "linalg_slogdet_with_lu",
    "_linalg_solve_ex": "linalg_solve_with_lu",
    "_unique2": "unique",
    "mT": "matrix_transpose",
    "mH": "matrix_adjoint",
    "matrix_H": "matrix_hermitian",
    "numpy_T": "reverse_dimensions",
    "linalg__powsum": "linalg_powsum",
    "_scaled_mm_v2": "scaled_mm_scale_lists",
    "_scaled_grouped_mm_v2": "scaled_grouped_mm_scale_lists",
    "fill_diagonal_": "fill_diagonal",
    "_fill_mem_eff_dropout_mask_": "dropout_mask_from_seed",
    "_thnn_fused_gru_cell": "gru_cell_with_workspace",
    "_thnn_fused_lstm_cell": "lstm_cell_with_workspace",
    "_thnn_fused_gru_cell_backward": "gru_cell_backward_from_workspace",
    "_thnn_fused_lstm_cell_backward": "lstm_cell_backward_from_workspace",
    "_thnn_differentiable_gru_cell_backward": "gru_cell_backward",
    "_thnn_differentiable_lstm_cell_backward": "lstm_cell_backward",
    "rrelu_with_noise_functional": "rrelu_with_noise",
    "cudnn_convolution_add_relu": "convolution_add_relu",
    "cudnn_convolution_relu": "convolution_relu",
    "mkldnn_linear_backward_input": "linear_backward_input",
    "mkldnn_linear_backward_weights": "linear_backward_weights",
}

# Spellings for independently varying tensor operands, scalar attributes,
# different result structures and different operations sharing a base name.
# A missing overload in a reviewed family is never emitted as another family.
_VARIANTS = {}


def _variants(ops, **overloads):
    for op in ops.split():
        _VARIANTS[op] = overloads


_variants(
    "add mul sub eq ne gt ge lt le fmod copysign bitwise_and bitwise_or bitwise_xor _add_relu",
    Tensor="",
    Scalar="scalar",
)
_variants("lerp masked_fill", Tensor="tensor", Scalar="scalar")
_variants("clamp clamp_min clamp_max", Tensor="", default="scalar")
_variants("searchsorted bucketize", Tensor="", Scalar="scalar")
_variants("_fused_adagrad _fused_adam _fused_adamw _fused_sgd", default="", tensor_lr="tensor_lr")
_variants(
    "_flash_attention_forward _scaled_dot_product_flash_attention", default="", quantized="with_descales"
)
_variants("_sparse_mm", default="", reduce="reduce")
_variants("randint_like", default="", low_dtype="", Tensor="tensor_high")
_variants("round", default="", decimals="decimals")
_variants("squeeze", default="", dims="dims")
_variants("prod", default="", dim_int="dim")
_variants("view", default="", dtype="reinterpret")
_variants("linalg_cond", default="", p_str="named_norm")
_variants("div", Tensor="", Scalar="scalar", Tensor_mode="rounding", Scalar_mode="scalar_rounding")
_variants("remainder", Tensor="", Scalar="scalar", Scalar_Tensor="scalar_left")
_variants("floor_divide", default="", Scalar="integer_scalar")
_variants(
    "bitwise_left_shift bitwise_right_shift", Tensor="", Tensor_Scalar="scalar", Scalar_Tensor="scalar_left"
)
_variants(
    "pow float_power isin",
    Tensor_Tensor="",
    Tensor_Scalar="scalar",
    Scalar="scalar_left",
    Scalar_Tensor="scalar_left",
)
_variants("xlogy", Tensor="", Scalar_Other="scalar", Scalar_Self="scalar_left")
_variants("special_zeta special_xlog1py", default="", other_scalar="scalar", self_scalar="scalar_left")
_variants(
    "linspace logspace",
    default="",
    Scalar_Tensor="tensor_end",
    Tensor_Scalar="tensor_start",
    Tensor_Tensor="tensor_bounds",
)
_variants(
    "normal",
    float_float="",
    Tensor_float="tensor_mean",
    float_Tensor="tensor_std",
    Tensor_Tensor="tensor_parameters",
)
_variants(
    "where",
    default="indices",
    self="tensor",
    ScalarSelf="scalar_self",
    ScalarOther="scalar_other",
    Scalar="scalars",
)
_variants("index_fill", int_Scalar="scalar", int_Tensor="")
_variants("bernoulli", default="", p="scalar", Tensor="probabilities")
_variants("scatter", src="", value="scalar", value_reduce="scalar_reduce")
_variants("repeat_interleave", Tensor="indices", self_Tensor="", self_int="scalar")
_variants("median nanmedian min max", default="", dim="dim")
_variants("split", Tensor="", sizes="sizes")
_variants("tensor_split", sections="", indices="indices", tensor_indices_or_sections="tensor")
_variants("hsplit vsplit dsplit", int="", array="indices")
_variants("quantile nanquantile narrow", default="", scalar="scalar", Tensor="tensor_start")
_variants("histogram", bin_ct="", bins_tensor="edges")
_variants("histogramdd", int_bins="", TensorList_bins="edges")
_variants("ctc_loss _ctc_loss _ctc_loss_backward", IntList="", default="", Tensor="tensor_lengths")
_variants("lstm gru rnn_tanh rnn_relu quantized_lstm quantized_gru", input="", data="packed")
_variants("trapezoid cumulative_trapezoid", dx="", x="coordinates")
_variants("atleast_1d atleast_2d atleast_3d", default="", Sequence="sequence")
_variants("gradient", scalararray="", scalarrayarray="per_axis_spacing", tensorarray="coordinates")
_variants("linalg_matrix_rank linalg_pinv", atol_rtol_float="", atol_rtol_tensor="tensor_tolerances")
_variants("fake_quantize_per_tensor_affine", default="", tensor_qparams="tensor_parameters")
_variants("quantize_per_tensor", default="", tensor_qparams="tensor_parameters", tensors="list")
_variants("dequantize", self="", tensors="list")
_variants("_foreach_mul", List="list", Scalar="scalar", Tensor="tensor", ScalarList="scalar_list")
_variants(
    "_foreach_add _foreach_sub _foreach_div _foreach_pow _foreach_maximum _foreach_minimum _foreach_lerp",
    List="",
    Scalar="scalar",
    Tensor="tensor",
    ScalarList="scalar_list",
    ScalarAndTensor="scalar_left",
)
_variants("_foreach_addcdiv _foreach_addcmul", Scalar="scalar", ScalarList="scalar_list", Tensor="tensor")
_variants(
    "special_chebyshev_polynomial_t special_chebyshev_polynomial_u "
    "special_chebyshev_polynomial_v special_chebyshev_polynomial_w "
    "special_shifted_chebyshev_polynomial_t special_shifted_chebyshev_polynomial_u "
    "special_shifted_chebyshev_polynomial_v special_shifted_chebyshev_polynomial_w "
    "special_hermite_polynomial_h special_hermite_polynomial_he "
    "special_laguerre_polynomial_l special_legendre_polynomial_p",
    default="",
    n_scalar="fixed_degree",
    x_scalar="fixed_argument",
)


# Prefer an explicit general form when simpler overloads only fix defaults.
_PREFERRED = {
    "std": "correction",
    "std_mean": "correction",
    "var": "correction",
    "var_mean": "correction",
    "mean": "dim",
    "sum": "dim_IntList",
    "prod": "dim_int",
    "all": "dims",
    "any": "dims",
    "sort": "stable",
    "argsort": "stable",
    "count_nonzero": "dim_IntList",
    "flatten": "using_ints",
    "log_softmax": "int",
    "select": "int",
    "transpose": "int",
    "unbind": "int",
    "unflatten": "int",
    "stft": "center",
    "rsub": "Scalar",
    "index": "Tensor",
    "movedim": "intlist",
    "meshgrid": "indexing",
    "hamming_window": "periodic_alpha_beta",
    "hann_window": "periodic",
    "blackman_window": "periodic",
    "bartlett_window": "periodic",
    "kaiser_window": "beta",
    "randint": "low",
    "randint_like": "low_dtype",
    "random": "from",
    "eye": "m",
    "embedding_bag": "padding_idx",
    "_sparse_sum": "dim",
    "arange": "start_step",
    "range": "step",
    "__interpolate": "size_list_scale_list",
}
_HEADER = re.compile(r"aten::(\w+)(?:\.(\w+))?\((.*)\) -> (.+)")
_NAME = re.compile(r"[a-z][a-z0-9_]*")
_SCALAR_RESULTS = _words(
    "allclose equal is_nonzero _choose_qparams_per_tensor _nested_tensor_from_mask_left_aligned"
)
_ONLY_INPLACE = _words("fill_diagonal_ _fill_mem_eff_dropout_mask_")


def _candidate(schema, existing):
    match = _HEADER.fullmatch(schema)
    if not match:
        return None
    op, overload, args, result = match.groups()
    overload = overload or "default"
    if "Tensor" not in result and not (op in _SCALAR_RESULTS and "Tensor" in args):
        return None
    if (
        ("!" in args or op.endswith("_"))
        and op not in _ONLY_INPLACE
        or op.endswith("_unsafe")
        or "Dict(" in schema
        or op.endswith("_copy")
        and op != "index_copy"
        or op.startswith(_EXCLUDE_PREFIXES)
        and op not in _RENAME
        or op in _ALIASES
        or op in _EXCLUDE
    ):
        return None
    name = _RENAME.get(op, op.lstrip("_"))
    if op in _VARIANTS:
        suffix = _VARIANTS[op].get(overload)
        if suffix is None:
            return None
        if suffix:
            name += "_" + suffix
    if name in existing or _EXISTING.get(name) in existing:
        return None
    if not _NAME.fullmatch(name):
        return None
    rank = (overload != _PREFERRED.get(op, "default"), overload != "default", overload)
    return name, rank


def select(schemas, existing):
    """Return a deterministic canonical name -> full ATen signature."""
    selected = {}
    for schema in schemas:
        candidate = _candidate(schema, existing)
        if candidate:
            name, rank = candidate
            entry = rank, schema
            if name not in selected or entry < selected[name]:
                selected[name] = entry
    return {k: selected[k][1] for k in sorted(selected)}


# Reviewed *additional* namespaces. A quantized contract here must carry
# requantization parameters, packed weights, dynamic quantization or a fused
# epilogue. Pure changes to the tensor storage dtype are deliberately absent.
_SUPPLEMENTAL = {
    "prims::broadcast_in_dim": "broadcast_in_dim",
    "prims::cbrt": "cbrt",
    "prims::xor_sum": "xor_sum",
    "rngprims::philox_rand": "philox_rand",
    "static_runtime::signed_log1p": "signed_log1p",
    "static_runtime::select_tensor": "select_tensor",
    "inductor::_mm_plus_mm": "mm_plus_mm",
    "quantized::conv2d.new": "quantized_conv2d",
    "quantized::conv2d_relu.new": "quantized_conv2d_relu",
    "quantized::conv3d.new": "quantized_conv3d",
    "quantized::conv3d_relu.new": "quantized_conv3d_relu",
    "quantized::embedding_byte": "quantized_embedding",
    "quantized::embedding_bag_byte": "quantized_embedding_bag",
    "quantized::embedding_bag_byte_prepack": "embedding_bag_pack_rows",
    "quantized::embedding_bag_byte_prepack_with_rowwise_min_max": "embedding_bag_pack_rows_with_bounds",
    "quantized::embedding_bag_byte_rowwise_offsets": "embedding_bag_rowwise_offsets",
    "quantized::embedding_bag_byte_unpack": "embedding_bag_unpack_rows",
}
for _op in _words("""
    add add_relu batch_norm_relu cat cat_relu celu conv1d conv1d_dynamic conv1d_relu
    conv2d_add conv2d_add_relu conv2d_dynamic conv3d_dynamic conv_transpose1d
    conv_transpose1d_dynamic conv_transpose2d conv_transpose2d_dynamic conv_transpose3d
    conv_transpose3d_dynamic elu group_norm hardswish instance_norm layer_norm leaky_relu
    linear linear_dynamic linear_leaky_relu linear_relu linear_relu_dynamic linear_tanh
    matmul mul mul_relu prelu sigmoid softmax
"""):
    _SUPPLEMENTAL["quantized::" + _op] = "quantized_" + _op
for _op in _words("gru lstm rnn_relu rnn_tanh"):
    _name = "quantized_" + _op + "_cell_dynamic"
    _SUPPLEMENTAL["quantized::" + _name] = _name
for _op in _words("qlinear qlinear_dynamic qlinear_relu qlinear_relu_dynamic"):
    _SUPPLEMENTAL["sparse::" + _op] = "sparse_" + _op
for _op in _words("qadd qadd_relu qmul"):
    _SUPPLEMENTAL["onednn::" + _op + ".tensor"] = _op + "_explicit_scales"
for _op in _words("qconv1d_pointwise qconv2d_pointwise qconv3d_pointwise qlinear_pointwise"):
    _SUPPLEMENTAL["onednn::" + _op] = _op
for _op in _words("qconv2d_pointwise qlinear_pointwise"):
    for _overload in _words("binary tensor binary_tensor"):
        _SUPPLEMENTAL["onednn::" + _op + "." + _overload] = _op + "_" + _overload


def select_supplemental(schemas, existing):
    """Select distinct non-ATen extensions registered by the same PyTorch SDK."""
    selected = {}
    for schema in sorted(schemas):
        key, _, args = schema.partition("(")
        name = _SUPPLEMENTAL.get(key)
        if name and name not in existing and ") -> " in args and "Tensor" in args:
            selected[name] = schema
    return selected


def review_requirements(schema):
    """Flag areas requiring evidence beyond a dense tensor dispatch smoke test.

    This is a conservative triage aid. No combination of schema flags alone
    proves safety, accuracy or the presence of a kernel on a target device.
    """
    key, _, signature = schema.partition("(")
    namespace, _, family = key.partition("::")
    op = family.split(".")[0]
    arguments, _, result = signature.rpartition(") -> ")
    flags = []
    if namespace != "aten" or op.startswith(("_", "cudnn_", "mkldnn_")):
        flags.append("extension_or_internal")
    if "Tensor" not in arguments:
        flags.append("no_dispatch_tensor")
    if "!" in arguments:
        flags.append("mutable_storage")
    if "Tensor(" in result:
        flags.append("aliasing")
    if "Tensor" not in result:
        flags.append("scalar_result")
    if "Tensor[]" in signature or "Tensor?[]" in signature:
        flags.append("tensor_list")
    if "__torch__." in signature:
        flags.append("opaque_parameter")
    if any(s in op for s in ("sparse", "nested", "jagged", "quant", "pack", "fft", "complex")):
        flags.append("special_representation")
    if (
        "Generator" in arguments
        or any(s in op for s in ("rand", "dropout", "rrelu"))
        or "dropout" in arguments
    ):
        flags.append("rng")
    if (
        op
        in {
            "nonzero",
            "masked_select",
            "repeat_interleave",
            "bincount",
            "index",
            "unique_dim",
            "unique_consecutive",
            "unique_dim_consecutive",
            "_unique2",
            "one_hot",
        }
        or key == "aten::where"
    ):
        flags.append("data_dependent_shape")
    return flags


def main():
    """Print a reproducible inventory from a captured SDK or the active one."""
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schemas", type=Path, help="JSON list of str(FunctionSchema) records")
    parser.add_argument("--contracts", type=Path, default=Path(__file__).resolve().parents[1] / "contracts")
    parser.add_argument("--supplemental", action="store_true", help="include reviewed PyTorch extensions")
    args = parser.parse_args()
    if args.schemas:
        schemas = json.loads(args.schemas.read_text(encoding="utf-8"))
        if not isinstance(schemas, list) or not all(isinstance(s, str) for s in schemas):
            parser.error("--schemas must contain a JSON array of schema strings")
    else:
        import torch

        schemas = [str(op) for op in torch._C._jit_get_all_schemas()]
    existing = {path.stem for path in args.contracts.glob("*/*.json")}
    if not existing:
        parser.error("no contract files in " + str(args.contracts))
    chosen = select(schemas, existing)
    if args.supplemental:
        chosen.update(select_supplemental(schemas, existing | set(chosen)))
    print(
        json.dumps(
            {
                name: {"schema": schema, "review": review_requirements(schema)}
                for name, schema in chosen.items()
            },
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
