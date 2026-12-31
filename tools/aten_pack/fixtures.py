"""Small deterministic CPU dispatch fixtures for the SDK catalog.

The expected values are from PyTorch itself. These cases validate a generated
binding against its upstream operator; they cannot validate upstream math.
Only the reviewed argument constructors below may issue operations. In
particular, do not invent storage, native handles, workspace sizes, or indices
from arbitrary schema type strings.
"""

import copy
import json
import math

import torch

if __package__ and "." in __package__:
    from .. import aten_catalog
else:
    import aten_catalog


def _encode(value):
    if isinstance(value, torch.Tensor):
        if (
            value.layout != torch.strided
            or value.device.type != "cpu"
            or value.is_nested
            or value.dtype
            not in (
                torch.float32,
                torch.float64,
                torch.float16,
                torch.bfloat16,
                torch.bool,
                torch.int64,
                torch.int32,
                torch.int8,
                torch.int16,
                torch.uint8,
            )
            or value.numel() > 1200
            or value.ndim > 7
        ):
            raise ValueError("expected a small dense real CPU tensor")
        data = value.detach().reshape(-1).tolist()
        if not all(math.isfinite(i) and abs(i) < 1e6 for i in data):
            raise ValueError("nonfinite or out-of-range reference data")
        return {"dtype": str(value.dtype).split(".")[-1], "shape": list(value.shape), "values": data}
    if isinstance(value, dict):
        return {k: _encode(t) for k, t in value.items()}
    if isinstance(value, (list, tuple)):
        return [_encode(z) for z in value]
    if isinstance(value, (torch.device, torch.dtype, torch.memory_format, torch.layout)):
        return {"torch": str(value)}
    if isinstance(value, (float, int, str, bool, type(None))):
        return value
    raise ValueError(f"unrepresentable fixture type {type(value)}")


def generate(mapping, captured=(), *, unavailable=None):
    """Return additional {schema: [[[args, kwargs], result], ...]} records.

    The runtime is authoritative. Never call a user-supplied name or remap a
    changed signature. Unavailable or unrepresentable requests are reported in
    the optional dict. No RNG sampling or device kernels are needed here.
    """
    if unavailable is None:
        unavailable = {}
    schemas = [str(op) for op in torch._C._jit_get_all_schemas()]
    current = aten_catalog.select(schemas, set())
    current.update(aten_catalog.select_supplemental(schemas, set(current)))
    pending = {}
    for name, schema in mapping.items():
        if schema in captured:
            continue
        if current.get(name) != schema:
            unavailable[name] = "absent or different local schema"
        else:
            pending[name] = schema
    result = {}

    def run(names, *args, **kwargs):
        for name in names.split():
            if name not in pending:
                continue
            schema = pending[name]
            ns, key = schema.split("(")[0].split("::")
            op, _, overload = key.partition(".")
            try:
                func = getattr(getattr(getattr(torch.ops, ns), op), overload or "default")
                if str(func._schema) != schema:
                    raise ValueError("dispatcher schema mismatch")
                pack = _encode([args, kwargs])
                out = _encode(func(*copy.deepcopy(args), **copy.deepcopy(kwargs)))
                again = _encode(func(*copy.deepcopy(args), **copy.deepcopy(kwargs)))
                if out != again:
                    raise ValueError("result varies across identical invocations")
                item = [pack, out]
                if len(json.dumps(item, allow_nan=False)) > 42000:
                    raise ValueError("fixture exceeds size limit")
                if item not in result.get(schema, []):
                    result.setdefault(schema, []).append(item)
            except (AttributeError, ImportError, RuntimeError, TypeError, ValueError, IndexError) as err:
                unavailable[name] = (str(err) or type(err).__name__).splitlines()[0][:180]

    with torch.no_grad(), torch.device("cpu"):
        _cases(run, pending)
    for name, schema in pending.items():
        if schema not in result:
            unavailable.setdefault(name, "no reviewed dense CPU fixture")
    return result


def f(*shape):
    """Small positive values valid for logs, divisions, and inverse trig."""
    return torch.linspace(0.125, 0.875, math.prod(shape), dtype=torch.float32).reshape(shape)


def it(*values):
    return torch.tensor(values, dtype=torch.long)


def _cases(run, mapping):
    x = f(2, 3)
    v = f(3)
    q = it(1, 2, 1)
    for name, schema in mapping.items():
        if name.startswith("foreach_") and schema.startswith("aten::_foreach_"):
            aa = []
            for i, arg in enumerate(schema.split("(")[1].split(")")[0].split(", ")):
                typ = arg.split()[0]
                if "=" in arg or typ == "*":
                    break
                if typ not in ("Tensor[]", "Scalar", "Scalar[]", "Tensor"):
                    break
                aa.append(
                    {
                        "Tensor[]": [x / (i + 1), v / (i + 1)],
                        "Scalar": 0.625,
                        "Scalar[]": [0.625, 0.375],
                        "Tensor": torch.tensor([0.625, 0.375]) if "scalars" in arg else torch.tensor(0.625),
                    }[typ]
                )
            run(name, *aa)
        if name.endswith("_fixed_argument"):
            run(name, 0.75, it(0, 1, 2, 3, 4).float())
        if name.endswith("_fixed_degree"):
            run(name, x, 3)
        if name.startswith("bitwise_") and name.endswith("_scalar"):
            run(name, q, 1)
        if name.startswith("bitwise_") and name.endswith("_scalar_left"):
            run(name, 6, q)
    run("cbrt", x)
    run("xor_sum", q, [0])
    run("broadcast_in_dim", v, [2, 3], [1])
    _pointwise_and_reductions(run)
    _movement_and_indexing(run)
    _spatial(run)
    _linear_algebra(run)
    _losses(run)
    _normalization_and_quantization(run)
    _sequence(run)
    _optimizers(run)
    _spectral(run)
    _dense_alternatives(run)


def _dense_alternatives(run):
    """Some upstream examples have empty outputs or nondefault layout options."""
    x = f(2, 3)
    a = torch.tensor([[2.0, 0.0], [0.5, 1.0]])
    run("cholesky_inverse", a)
    run("cholesky_solve", x, a)
    run("clone ones_like zeros_like", x)
    run("full_like remainder_scalar", x, 0.375)
    run("nonzero_static", x > 0.25, size=6)
    run("searchsorted", f(5), x)
    run("unique", it(2, 2, 4), True, True, True)
    run("unique_consecutive", it(1, 2, 2), True, True)
    run("im2col", f(1, 2, 3, 3), [2, 2], [1, 1], [0, 0], [1, 1])
    run("col2im", f(1, 8, 4), [3, 3], [2, 2], [1, 1], [0, 0], [1, 1])
    run(
        "special_bessel_y0 special_bessel_y1 special_erfcx special_modified_bessel_k0 "
        "special_modified_bessel_k1 special_scaled_modified_bessel_k0 special_scaled_modified_bessel_k1",
        x,
    )
    run(
        "embedding_bag_backward",
        a,
        it(1, 2, 1),
        it(0, 2),
        it(0, 0, 1),
        it(2, 1),
        it(2, 1),
        4,
        False,
        1,
        False,
        None,
    )
    run("embedding_bag_per_sample_weights_backward", a, f(4, 2), it(1, 2, 1), it(0, 2), it(0, 0, 1), 0)


def _pointwise_and_reductions(run):
    x = f(2, 3)
    y = x.flip(1)
    v = f(3)
    u = f(2)
    mask = x > 0.4
    run(
        "square special_ndtr relu6 selu fliplr flipud flatten ravel diff msort diag diagflat "
        "resolve_conj resolve_neg matrix_adjoint matrix_hermitian matrix_transpose reverse_dimensions "
        "real conj conj_physical nanmean norm_except_dim neg_view choose_qparams_per_tensor "
        "trapezoid cumulative_trapezoid",
        x,
    )
    run("isfinite", torch.tensor([2.0, 0.0, -0.5]))
    run("is_nonzero", torch.tensor(0.375))
    run("argsort", y, stable=True)
    run("cdist", x, y)
    run("cov corrcoef pdist nuclear_norm", x)
    run(
        "dist cosine_similarity pairwise_distance isclose euclidean_dist inner float_power igamma igammac",
        x,
        y,
    )
    run("special_zeta", x + 2, y)
    run("special_zeta_scalar", x + 2, 0.5)
    run("special_zeta_scalar_left", 2.375, x)
    run(
        "clamp_max_scalar fmod_scalar copysign_scalar float_power_scalar xlogy_scalar special_xlog1py_scalar",
        x,
        0.5,
    )
    run("float_power_scalar_left xlogy_scalar_left special_xlog1py_scalar_left remainder_scalar_left", 0.5, x)
    run("div_scalar_rounding", x, 0.375, rounding_mode="floor")
    run("isin_scalar", x, 0.125)
    run("isin_scalar_left bucketize_scalar", 0.125, v)
    run("searchsorted_scalar", v, 0.5)
    run("trapezoid_coordinates cumulative_trapezoid_coordinates", x, v)
    run("gradient", x, spacing=1.0, dim=[0, 1])
    run("gradient_per_axis_spacing", x, spacing=[1.0, 0.5], dim=[0, 1])
    run("gradient_coordinates", x, spacing=[u, v], dim=[0, 1])
    run("argsort", x, stable=True, descending=True)
    run("add_relu", x - 0.5, y - 0.5)
    run("add_relu_scalar", x - 0.5, 0.125)
    run("where_indices", mask)
    run("where_scalar_other", mask, x, 0.25)
    run("where_scalar_self", mask, 0.25, y)
    run("where_scalars", mask, 0.25, 0.5)
    run("masked_select_backward", f(int(mask.sum())), x, mask)
    run("quantile nanquantile", x, torch.tensor([0.25, 0.5, 0.75]))
    run("prelu", x, v)


def _movement_and_indexing(run):
    x = f(2, 3)
    y = x.flip(1)
    v = f(3)
    u = f(2)
    z = f(2, 2)
    q = it(1, 2, 1)
    run("addmm_activation", x, z, y)
    run("chunk tensor_split", x, 2)
    run("tensor_split_indices", x, [1])
    run("tensor_split_tensor", x, it(1))
    run("split_sizes", x, [1, 1])
    run("dstack column_stack hstack vstack flatten_dense_tensors", [x, y])
    run("unflatten_dense_tensors", f(12), [x, y])
    run("broadcast_tensors", [x, v])
    run("cartesian_prod", [v, u])
    run("combinations vander linalg_vander", v)
    run("meshgrid", [v, u], indexing="ij")
    run("one_hot", q, 3)
    run("outer", v, u)
    run("tile", x, [2, 1])
    run("reshape", x, [3, 2])
    run("reshape_from_tensor", x, it(3, 2))
    run("reshape_as view_as", x, f(3, 2))
    run("unflatten", f(6), 0, [2, 3])
    run("expand_as", v, x)
    run("movedim", x, [1], [0])
    run("dim_arange log_softmax unique_dim unique_dim_consecutive", x, 1)
    run("fill_diagonal", x, 0.25)
    run("narrow", x, 1, 1, 2)
    run("narrow_tensor_start", x, 1, torch.tensor(1), 2)
    run("take_along_dim", x, torch.tensor([[1], [0]]), 1)
    run("repeat_interleave", x, q, 1)
    run("repeat_interleave_scalar", x, 2, 1)
    run("frobenius_norm", x, [0, 1])
    run("range", 0, 4, 1)
    run("trace_backward", torch.tensor(0.625), [2, 3])
    run("vsplit hsplit", f(4, 4), 2)
    run("vsplit_indices hsplit_indices", f(4, 4), [1, 3])
    run("dsplit", f(2, 2, 4), 2)
    run("dsplit_indices", f(2, 2, 4), [1, 3])
    run("index_select_backward", x, [2, 3], 1, q)
    run("gather_backward", x, y, 1, torch.tensor([[1, 0, 2], [0, 1, 1]]), False)
    run("scatter_scalar_reduce", x, 1, torch.tensor([[1], [2]]), 0.25, reduce="add")
    run("value_selecting_reduction_backward", u, 1, it(1, 2), [2, 3], False)
    run("sum_to_size", x, [1, 3])
    run("tensordot", x, y, [1], [1])
    run("einsum", "ij,jk->ik", [z, x])
    run("quantile_scalar nanquantile_scalar", x, 0.5)
    run("cummaxmin_backward", x, y, y.cummax(1).indices, 1)
    run("cumprod_backward", x, y, 1, y.cumprod(1))
    run("embedding_backward", f(3, 2), q, 4, -1, False, False)
    run("embedding_bag", f(4, 2), q, it(0, 2), False, 1, False, None, False, None)
    run("embedding_renorm", f(4, 2), q, 0.5, 2.0)
    run("convert_indices_from_coo_to_csr", it(0, 1, 1, 2), 3)
    run("convert_indices_from_csr_to_coo", it(0, 1, 3, 4), it(0, 0, 1, 2))
    run("dirichlet_grad", x, x + 1, torch.full_like(x, 5.0))
    run("embedding_bag_dense_backward", z, q, it(0, 0, 1), it(2, 1), it(2, 1), 4, False, 1, None)
    run("rowwise_prune", x, torch.tensor([True, False]), torch.int64)
    run("jagged_to_padded_dense_forward", f(5, 2), [it(0, 2, 5)], [3])
    run("padded_dense_to_jagged_forward", f(2, 3, 2), [it(0, 2, 5)], 5)


def _spatial(run):
    x = f(2, 3)
    v = f(3)
    u = f(2)
    run("pad pad_circular", x, [1, 1])
    for d in (1, 2, 3):
        run(f"atleast_{d}d", torch.tensor(0.25))
        run(f"atleast_{d}d_sequence", [v, torch.tensor(0.375)])
        run(f"adaptive_avg_pool{d}d adaptive_max_pool{d}d", f(1, 2, *([4] * d)), [2] * d)
        run(f"avg_pool{d}d max_pool{d}d max_pool{d}d_with_indices", f(1, 2, *([4] * d)), [2] * d)
        run(f"conv{d}d conv_transpose{d}d", f(1, 2, *([4] * d)), f(2, 2, *([2] * d)), u)
        run(f"reflection_pad{d}d replication_pad{d}d", f(1, 2, *([3] * d)), [1, 1] * d)
        run(
            f"reflection_pad{d}d_backward replication_pad{d}d_backward",
            f(1, 2, *([5] * d)),
            f(1, 2, *([3] * d)),
            [1, 1] * d,
        )
        for mode in ("nearest", "nearest_exact"):
            run(f"upsample_{mode}{d}d", f(1, 2, *([2] * d)), [3] * d)
            run(f"upsample_{mode}{d}d_backward", f(1, 2, *([3] * d)), [3] * d, [1, 2] + [2] * d)
    for mode in ("bilinear", "bicubic"):
        run(f"upsample_{mode}2d_aa", f(1, 2, 4, 4), [2, 2], False)
        run(f"upsample_{mode}2d_aa_backward", f(1, 2, 2, 2), [2, 2], [1, 2, 4, 4], False)
    run("affine_grid_generator", f(1, 2, 3), [1, 1, 2, 3], False)
    run("affine_grid_generator_backward", f(1, 2, 3, 2), [1, 1, 2, 3], False)
    run("grid_sampler", f(1, 2, 3, 4), f(1, 2, 3, 2), 0, 0, False)
    run("interpolate", f(1, 2, 3, 3), [2, 2], None, "nearest")
    run("conv_tbc", f(4, 1, 2), f(2, 2, 3), v)
    run("conv_tbc_backward", f(3, 1, 3), f(4, 1, 2), f(2, 2, 3), v, 0)
    run("convolution_mode", f(1, 2, 4), f(3, 2, 2), v, [1], "valid", [1], 1)
    run(
        "convolution_double_backward",
        f(1, 2, 4),
        f(3, 2, 2),
        v,
        f(1, 3, 3),
        f(3, 2, 2),
        f(1, 2, 4),
        [1],
        [0],
        [1],
        False,
        [0],
        1,
        [True] * 3,
    )


def _linear_algebra(run):
    x = f(2, 3)
    y = x.flip(1)
    u = f(2)
    z = f(2, 2)
    q = it(1, 2, 1)
    # Positive definite and well separated eigenvalues.
    a = torch.tensor([[3.0, 0.5], [0.5, 2.0]])
    run(
        "linalg_cholesky linalg_cond linalg_det linalg_eigh linalg_eigvalsh linalg_inv linalg_ldl_factor "
        "linalg_lu_factor linalg_matrix_rank linalg_norm linalg_pinv linalg_powsum linalg_slogdet linalg_svd "
        "linalg_svdvals logdet",
        a,
    )
    run("linalg_cond_named_norm", a, "fro")
    run("linalg_matrix_norm", a, 2)
    run("linalg_matrix_power", a, 3)
    run("linalg_matrix_rank_tensor_tolerances", a, atol=torch.tensor(0.001))
    run("linalg_multi_dot", [a, z, x])
    run("linalg_solve linalg_solve_ex matrix_exp_backward", a, z)
    run("linalg_tensorsolve", a, u)
    run("linalg_tensorinv", a, 1)
    run("linalg_vecdot kron standard_gamma_grad", x, y)
    run("linear", x, y, u)
    run("bilinear", x, y, f(2, 3, 3), u)
    run("compute_linear_combination", f(2, 2, 2), a)
    run("isreal contiguous", x)
    run("view_reinterpret", q, torch.int32)
    run("weight_norm weight_norm_interface", x, f(2, 1))
    run("weight_norm_interface_backward", y, x, f(2, 1), torch.linalg.vector_norm(x, dim=1, keepdim=True), 0)
    run("histogramdd", x, 3)
    run("histogramdd_edges", x, [torch.tensor([0.0, 0.5, 1.0]) for _ in range(3)])


def _losses(run):
    x = f(2, 3)
    y = x.flip(1)
    v = f(3)
    mask = x > 0.4
    run("hinge_embedding_loss", v, torch.tensor([-1.0, 1.0, -1.0]))
    run("cosine_embedding_loss", x, y, torch.tensor([1.0, -1.0]))
    run("margin_ranking_loss", x, y, torch.where(mask, 1.0, -1.0))
    run("kl_div", x.log_softmax(1), y.softmax(1))
    run("cross_entropy_loss", x, it(2, 0))
    run("multilabel_margin_loss", x, torch.tensor([[1, 2, -1], [2, -1, -1]]))
    run("l1_loss", x, y)
    run("triplet_margin_loss", x, y, y + 0.25)
    run("poisson_nll_loss", x, y, True, False, 1e-8, 1)
    run("nll_loss nll_loss_nd", x.log_softmax(1), it(1, 2))
    run("nll_loss2d", f(1, 3, 2, 2).log_softmax(1), torch.tensor([[[1, 0], [2, 1]]]))
    # Zero-length target: all entries of the DP state correspond to valid blank paths.
    lp = f(3, 1, 3).log_softmax(-1)
    target = torch.ones((1, 1), dtype=torch.long)
    for suff, ils, tls in [("", [3], [0]), ("_tensor_lengths", it(3), it(0))]:
        run("ctc_loss" + suff, lp, it(1, 2), ils, it(2) if suff else [2])
        run("ctc_loss_with_log_alpha" + suff, lp, target, ils, tls)
        nll, alpha = torch.ops.aten._ctc_loss.default(lp, target, [3], [0])
        run("ctc_loss_backward" + suff, torch.ones(1), lp, target, ils, tls, nll, alpha, 0)


def _normalization_and_quantization(run):
    x = f(2, 3)
    y = x.flip(1)
    v = f(3)
    mask = x > 0.4
    run("group_norm", f(2, 4, 3), 2)
    run("instance_norm", f(2, 3, 4), v, v, None, None, True, 0.1, 1e-5, False)
    run("batch_norm_update_stats", x, None, None, 0.1)
    run("native_batch_norm_legit_functional", x, v, v, v.clone(), v.clone(), True, 0.1, 1e-5)
    run("batch_norm_with_update_functional batch_norm_no_update", x, v, v, v.clone(), v.clone(), 0.1, 1e-5)
    run("masked_softmax", x, mask & (x < 0.8), 1, 2)
    valid = torch.tensor([[True, False, True], [True, True, False]])
    run("masked_softmax_backward", x, y.masked_fill(~valid, -torch.inf).softmax(1), ~valid, 1)
    run(
        "nested_tensor_from_mask_left_aligned",
        f(2, 3, 2),
        torch.tensor([[True, True, False], [True, False, False]]),
    )
    run("rrelu", x - 0.5)
    run("rrelu_with_noise", x - 0.5, torch.zeros_like(x))
    # Dropout inference paths do not consume RNG state.
    run("alpha_dropout dropout native_dropout feature_dropout feature_alpha_dropout", x, 0.25, False)
    run("amp_foreach_non_finite_check_and_unscale", [x, y], torch.zeros(1), torch.tensor([0.5]))
    run(
        "amp_update_scale",
        torch.tensor([2.0]),
        torch.tensor([1], dtype=torch.int32),
        torch.zeros(1),
        2.0,
        0.5,
        2,
    )
    run(
        "fake_quantize_per_channel_affine fake_quantize_per_channel_affine_cachemask",
        x,
        v / 8,
        torch.zeros(3, dtype=torch.int32),
        1,
        -8,
        7,
    )
    run("fake_quantize_per_tensor_affine fake_quantize_per_tensor_affine_cachemask", x, 0.0625, 0, -8, 7)
    run(
        "fake_quantize_per_tensor_affine_cachemask_backward fake_quantize_per_channel_affine_cachemask_backward",
        x,
        mask,
    )
    run(
        "fake_quantize_per_tensor_affine_tensor_parameters",
        x,
        torch.tensor([0.0625]),
        torch.tensor([0], dtype=torch.int32),
        -8,
        7,
    )
    run(
        "fake_quantize_per_tensor_affine_cachemask_tensor_qparams",
        x,
        torch.tensor([0.0625]),
        torch.tensor([0], dtype=torch.int32),
        torch.ones(1, dtype=torch.long),
        -8,
        7,
    )
    for granularity, params in [
        ("tensor", [torch.tensor([0.0625]), torch.zeros(1)]),
        ("channel", [v / 8, torch.zeros(3), 1]),
    ]:
        name = "fake_quantize_learnable_per_" + granularity + "_affine"
        run(name, x, *params, -8, 7)
        run(name + "_backward", y, x, *params, -8, 7)
    run(
        "fused_moving_avg_obs_fq_helper_functional",
        x,
        it(1),
        it(1),
        torch.zeros(1),
        torch.ones(1),
        torch.ones(1),
        torch.zeros(1, dtype=torch.int32),
        0.1,
        -8,
        7,
        0,
    )


def _sequence(run):
    x = f(2, 3)
    z = f(2, 2)
    a = torch.tensor([[3.0, 0.5], [0.5, 2.0]])
    run("glu_jvp", torch.nn.functional.glu(f(2, 4)), f(2, 4), f(2, 4) + 0.25, 1)
    run("glu_backward_jvp", f(2, 4), z, f(2, 4), a, f(2, 4) + 0.25, 1)
    run("pad_sequence", [x, f(1, 3)])
    run("pack_padded_sequence", f(3, 2, 3), it(3, 2), False)
    run("pack_padded_sequence_backward", f(5, 3), [3, 2, 3], it(2, 2, 1), False)
    run("pad_packed_sequence", f(5, 3), it(2, 2, 1), False, 0.0, 3)
    run("pack_sequence", f(5, 3), it(2, 2, 1), it(0, 1), it(0, 1))
    for name, gates in [("rnn_relu", 1), ("rnn_tanh", 1), ("lstm", 4), ("gru", 3)]:
        n = gates * 2
        params = [f(n, 3), f(n, 2), f(n), f(n)]

        def state(*s, name=name):
            return [f(*s), f(*s)] if name == "lstm" else f(*s)

        run(name + "_cell", x, state(2, 2), *params)
        run(name, f(3, 2, 3), state(1, 2, 2), params, True, 1, 0.0, False, False, False)
        run(name + "_packed", f(5, 3), it(2, 2, 1), state(1, 2, 2), params, True, 1, 0.0, False, False)
    run("gru_cell_backward", z, f(2, 6), f(2, 6), a, f(6), f(6))
    run("lstm_cell_backward", z, z, f(2, 8), f(2, 8), f(8), f(8), a, z)
    r = f(1, 2, 3, 4)
    run("scaled_dot_product_attention scaled_dot_product_attention_math", r, r.flip(-1), r + 0.25)
    b = f(1, 3, 4)
    run("transform_bias_rescale_qkv", f(1, 3, 12), f(12), 2)
    run("native_multi_head_attention", b, b, b, 4, 2, f(12, 4), f(12), f(4, 4), f(4))
    run(
        "transformer_encoder_layer_fwd",
        b,
        4,
        2,
        f(12, 4),
        f(12),
        f(4, 4),
        f(4),
        True,
        False,
        1e-5,
        f(4),
        f(4),
        f(4),
        f(4),
        f(8, 4),
        f(8),
        f(4, 8),
        f(4),
    )


def _optimizers(run):
    x = f(2, 3)
    y = x.flip(1)
    for suffix, lr in [("", 0.01), ("_tensor_lr", torch.tensor(0.01))]:
        run(
            "fused_adam" + suffix + " fused_adamw" + suffix,
            [x],
            [y],
            [x * 0.1],
            [x * 0.05],
            [x * 0.08],
            [torch.tensor(1.0)],
            lr=lr,
            beta1=0.9,
            beta2=0.99,
            weight_decay=0.1,
            eps=1e-6,
            amsgrad=True,
            maximize=False,
        )
        run(
            "fused_adagrad" + suffix,
            [x],
            [y],
            [x * 0.1],
            [torch.tensor(1.0)],
            lr=lr,
            lr_decay=0.01,
            weight_decay=0.1,
            eps=1e-6,
            maximize=False,
        )
        run(
            "fused_sgd" + suffix,
            [x],
            [y],
            [x * 0.1],
            lr=lr,
            weight_decay=0.01,
            momentum=0.9,
            dampening=0.0,
            nesterov=False,
            maximize=False,
            is_first_step=False,
        )


def _spectral(run):
    x = f(2, 3)
    run("slice_scatter", x, f(2, 2), 1, 1, 3, 1)
    run("fft_fftshift fft_ifftshift", x)
    run("fft_fftfreq fft_rfftfreq", 8)
    run("bartlett_window hann_window blackman_window", 8, False)
    run("kaiser_window", 8, False, 1.5)
    run("hamming_window", 8, False, 0.54, 0.46)
    run("fft_irfft fft_irfft2 fft_irfftn fft_hfft fft_hfft2 fft_hfftn", x)
    run("stft", f(16), 4, 2, 4, torch.ones(4), True, "reflect", False, True, False)
