"""Generate public, metadata-only checks by ATen overload and operand roles.

A tensor role denotes the original schema argument. Explicit output roles
and attributes are resolved against the declaration, not a captured example.
No Torch dependency is needed when validating a previously generated package.
"""
from itertools import repeat

if __package__:
    from .metadata_windows import windows as _windows, contractions as _contractions
else:
    from metadata_windows import windows as _windows, contractions as _contractions


class Relations:
    def __init__(self, plan):
        self.plan = plan
        self.roles = {k.removeprefix("input_"): "a." + k for k in plan.inputs}
        self.roles.update((k, "a." + k) for k in plan.outputs)
        self.attrs = {k.removeprefix("param_"): "v." + k for k in plan.attrs}
        self.outputs = plan.outputs

    def call(self, name, *args):
        fields = [self.roles.get(a, self.attrs.get(a, a)) for a in args]
        return f"functional_metadata::{name}({', '.join(fields)})"

    def guard(self, condition):
        self.plan.require(condition, "compatible input dimensions and attributes")

    def shape(self, condition, *slots):
        # A joint condition can validate multiple destination slots atomically.
        slots = slots or self.outputs
        self.plan.shape(slots[0], condition)
        self.plan.shapes.update(slots[1:])

    def types(self, *sources):
        slots = self.outputs
        if len(sources) != 1 and len(sources) != len(slots):
            raise ValueError("missing typed result role")
        for key, source in zip(slots, repeat(sources[0]) if len(sources) == 1 else sources):
            if source is None:
                continue
            if source == "Bool":
                condition = f"::infini::ops::detail::is_boolean_dtype(a.{key}.dtype())"
            else:
                value = self.roles[source] + ".dtype()" if source in self.roles else "DataType::k" + source
                condition = f"a.{key}.dtype() == {value}"
            self.plan.dtype(key, condition)

    def preserve(self, *sources):
        for key, role in zip(self.outputs, sources):
            self.shape(f"a.{key}.shape() == {self.roles[role]}.shape()", key)
        self.types(*sources)

    def selected(self, role):
        fallback = self.roles[role] + ".dtype()" if role else "DataType::kFloat32"
        self.plan.dtype("out0", self.call("selected_dtype", "out0", "dtype", fallback))


def complete(plan, symbol, functional):
    op, _, overload = symbol.partition(".")
    r = Relations(plan)
    plan.headers.add("geometry")
    if plan.shapes:
        _auxiliary(r, op)
    elif "grad_output" in plan.inputs:
        _derivatives(r, op)
    elif _indexing(r, op, overload):
        plan.headers.add("indexing")
    elif _elements(r, op):
        pass
    elif _layout(r, op, overload):
        plan.headers.add("layout")
    elif _spectral(r, op, functional):
        plan.headers.add("spectral")
    elif _matrix(r, op):
        plan.headers.add("matrix")
    elif _windows(r, op):
        plan.headers.add("windows")
    elif _statistics(r, op):
        plan.headers.add("statistics")
    elif _sequences(r, op):
        plan.headers.add("sequences")
    elif _contractions(r, op):
        plan.headers.add("contractions")
    if not plan.shapes and not plan.extra_types:
        plan.headers.discard("geometry")


def _auxiliary(r, op):
    """An index, mask or factorization check alone cannot validate its siblings."""
    if op in {"linalg_cholesky_ex", "linalg_eigh"}:
        if op == "linalg_eigh":
            r.shape("a.out1.shape() == a.input_self.shape()", "out1")
            r.types("self")
        else:
            r.shape(r.call("batch_prefix", "self", "out1", "2"), "out1")
            r.types(None, "Int32")
    elif op.startswith("_fake_quantize_learnable_") and op.endswith("_backward"):
        r.shape("a.out1.shape() == a.input_scale.shape()", "out1")
        r.shape("a.out2.shape() == a.input_zero_point.shape()", "out2")
        r.types(None, "scale", "zero_point")
    elif op.startswith("fake_quantize_per_") and op.endswith("_cachemask"):
        r.shape("a.out1.shape() == a.input_self.shape()", "out1")
        r.types(None, "Bool")
    elif op.startswith(("adaptive_max_pool", "fractional_max_pool")):
        rank = int(op[-2])
        r.guard(f"v.param_output_size.size() == {rank} && "
                f"(a.input_self.ndim() == {rank + 1} || a.input_self.ndim() == {rank + 2})")
        r.shape(r.call("spatial", "self", "out0", "output_size"), "out0")
        r.types("self", None)
    elif op.startswith("max_pool") and op.endswith("_with_indices"):
        r.plan.headers.add("windows")
        rank = op.removesuffix("_with_indices")[-2]
        r.shape(r.call("pool", "self", "out0", rank, "kernel_size", "stride", "padding",
                       "dilation", "ceil_mode"), "out0")
        r.types("self", None)


def _derivatives(r, op):
    call = r.call
    if op in ("add", "sub"):
        r.shape(call("broadcast", "out0", "out1", "grad_output"))
        r.types("grad_output")
    elif op in ("mul", "pow", "rsqrt"):
        roles = list(r.roles)[1:1 + len(r.outputs)]
        r.preserve(*roles)
        if len(roles) == 2:
            r.guard(call("broadcast", *roles, "grad_output"))
    elif op == "masked_fill":
        r.shape(call("broadcast", "out0", "mask", "grad_output") + " && !a.out1.ndim()")
        r.types("grad_output")
    elif op == "mean":
        r.shape(call("reduce", "out0", "grad_output", "dim", "keepdim"))
        r.types("grad_output")
    elif op == "cross_entropy_loss":
        r.preserve("self")
    elif op == "repeat_interleave":
        r.plan.headers.add("indexing")
        r.shape(call("repeated", "out0", "grad_output", "dim", "output_size",
                     *(_repeats(r))))
        r.types("grad_output")


def _repeats(r):
    return ("&a.input_repeats", "0") if "repeats" in r.roles else ("nullptr", "repeats")


def _indexing(r, op, overload):
    call = r.call
    if op == "multinomial":
        r.shape(call("samples", "self", "out0", "num_samples", "replacement"))
        r.types("Int64")
    elif op == "masked_select":
        r.shape(call("selected", "self", "mask", "out0"))
        r.types("self")
    elif op == "where" and "condition" in r.roles and "self" not in r.roles:
        r.shape(call("where_indices", "condition", "out0"))
        r.plan.dtype("out0", call("all_of_type", "out0", "DataType::kInt64"))
    elif op in {"_unique2", "unique_consecutive", "unique_dim", "unique_dim_consecutive"}:
        r.shape(call("distinct", "self", r.attrs.get("dim", "std::nullopt"), "out0",
                     "return_inverse", "out1", "return_counts", "out2"))
        r.types("self", "Int64", "Int64")
    elif op == "repeat_interleave":
        if "self" in r.roles:
            r.shape(call("repeated", "self", "out0", "dim", "output_size", *_repeats(r)))
            r.types("self")
        elif overload == "Tensor":
            r.shape("a.input_repeats.ndim() == 1 && functional_metadata::typed_indices(a.input_repeats) && "
                    "a.out0.ndim() == 1 && (!v.param_output_size || "
                    "functional_metadata::extent(*v.param_output_size, a.out0.size(0)))")
            r.types("repeats")
        else:
            return False
    elif op == "segment_reduce":
        r.shape(call("segments", "data", "out0", "lengths", "offsets", "indices", "axis", "reduce"))
        r.types("data")
    elif op == "embedding_backward":
        r.shape("!v.param_sparse && a.input_grad.ndim() == a.input_indices.ndim()+1 && "
                "functional_metadata::typed_indices(a.input_indices) && "
                "std::equal(a.input_indices.shape().begin(), a.input_indices.shape().end(), "
                "a.input_grad.shape().begin()) && a.out0.ndim() == 2 && "
                "functional_metadata::extent(v.param_num_weights, a.out0.size(0)) && "
                "a.out0.size(1) == a.input_grad.size(a.input_indices.ndim())")
        r.types("grad")
    elif op == "masked_scatter_backward":
        r.shape(call("extents", "out0", "sizes"))
        r.types("grad_output")
    elif op == "index" and "indices" in r.roles:
        r.shape(call("integer_index", "self", "indices", "out0"))
        r.types("self")
    elif op == "index_select":
        r.shape(call("index_select", "self", "index", "out0", "dim"))
        r.types("self")
    elif op == "gather":
        r.shape("a.out0.shape() == a.input_index.shape()")
        r.types("self")
    elif op == "take_along_dim":
        r.shape(call("take_along", "self", "indices", "out0", "dim"))
        r.types("self")
    elif op == "one_hot":
        r.shape(call("identity_labels", "self", "out0", "num_classes"))
    elif op in ("nonzero", "nonzero_static"):
        r.shape(call("coordinates", "self", "out0", r.attrs.get("size", "std::nullopt")))
    elif op == "_dim_arange":
        r.shape("a.input_like.ndim() && functional_metadata::axis(a.input_like, v.param_dim) && "
                "functional_metadata::exactly(a.out0, {a.input_like.size("
                "functional_metadata::normalize(a.input_like, v.param_dim))})")
        r.types("Int64")
    elif op in ("_convert_indices_from_coo_to_csr", "_convert_indices_from_csr_to_coo"):
        if op.endswith("_csr"):
            r.shape("v.param_size >= 0 && a.input_self.ndim() == 1 && "
                    "functional_metadata::exactly(a.out0, {static_cast<std::size_t>(v.param_size)+1})")
        else:
            r.shape("a.input_col_indices.ndim() == 1 && functional_metadata::exactly(a.out0, "
                    "{std::size_t(v.param_transpose ? a.input_col_indices.size(0) : 2), "
                    "std::size_t(v.param_transpose ? 2 : a.input_col_indices.size(0))})")
        r.plan.dtype("out0", "a.out0.dtype() == (v.param_out_int32 ? DataType::kInt32 : DataType::kInt64)")
    else:
        return False
    return True


def _elements(r, op):
    call = r.call
    if op in {"logical_not", "logical_xor"}:
        r.shape("a.input_self.shape() == a.out0.shape()" if op == "logical_not" else
                call("broadcast", "self", "other", "out0"))
        r.types("Bool")
    elif op in {"logaddexp", "logaddexp2", "lerp", "_dirichlet_grad", "clamp", "normal"}:
        if "std" in r.attrs:
            r.guard("v.param_std >= 0")
        r.plan.headers.add("broadcast")
        roles = ["&" + r.roles[key.removeprefix("input_")] if not f.get("optional")
                 else f"a.{key} ? &*a.{key} : nullptr" for key, f in r.plan.inputs.items()]
        r.shape(call("broadcast_many", "out0", "{" + ", ".join(roles) + "}"))
        r.types(next(iter(r.roles)))
    elif op in {"logit_backward", "mish_backward", "rrelu_with_noise_backward", "log_sigmoid_backward",
                "elu_backward"}:
        role = "self_or_result" if op == "elu_backward" else "self"
        r.shape(call("broadcast", "grad_output", role, "out0"))
        r.types(role)
    elif op in {"logit", "msort", "random", "_weight_norm", "batch_norm_elemt", "masked_select_backward",
                "_masked_softmax", "cumprod_backward", "cummaxmin_backward", "glu_jvp",
                "glu_backward_jvp", "_masked_softmax_backward", "matrix_exp_backward"}:
        if op == "random":
            r.guard("!v.param_to || *v.param_to > v.param_from" if "from" in r.attrs else "v.param_to > 0")
        if op in ("_masked_softmax", "_masked_softmax_backward"):
            r.guard("::infini::ops::detail::is_boolean_dtype(a.input_mask.dtype())")
        role = next(k for k in ("self", "input", "v", "glu", "grad_x", "self_or_result", "output")
                    if k in r.roles)
        r.preserve(role)
    elif op == "rrelu_with_noise_functional":
        r.guard("v.param_lower <= v.param_upper && functional_metadata::same(a.input_self, a.input_noise)")
        r.preserve("self", "noise")
    elif op in ("log_softmax", "_safe_softmax", "_log_softmax_backward_data"):
        r.shape("a.out0.shape() == " + r.roles.get("self", r.roles.get("output")) + ".shape()")
        if "input_dtype" in r.attrs:
            # Only a promoted half-to-float forward needs a downcast here.
            r.plan.dtype("out0", "a.out0.dtype() == (a.input_grad_output.dtype() == DataType::kFloat32 && "
                         'v.param_input_dtype == "float16" ? DataType::kFloat16 : a.input_grad_output.dtype())')
        else:
            r.selected("self")
    elif op == "log_sigmoid_forward":
        r.shape("a.out0.shape() == a.input_self.shape() && (a.out1.shape() == a.input_self.shape() || "
                "functional_metadata::exactly(a.out1, {0}))")
        r.types("self")
    elif op == "_weight_norm_interface":
        r.shape("a.out0.shape() == a.input_v.shape() && a.out1.shape() == a.input_g.shape()")
        r.plan.dtype("out0", "a.out0.dtype() == a.input_v.dtype()")
        r.plan.dtype("out1", "a.out1.dtype() == (a.input_g.dtype() == DataType::kFloat64 ? "
                     "DataType::kFloat64 : DataType::kFloat32)")
    elif op == "_weight_norm_interface_backward":
        r.preserve("saved_v", "saved_g")
    elif op == "_prelu_kernel_backward":
        r.preserve("self", "self")
    elif op == "frexp":
        r.shape("a.input_self.shape() == a.out0.shape() && a.out0.shape() == a.out1.shape()")
        r.types("self", "Int32")
    elif op == "glu":
        r.shape(call("scaled_axis", "self", "out0", "dim", "1", "2"))
        r.types("self")
    elif op == "view" and "dtype" in r.attrs:
        r.shape("a.input_self.ndim() ? functional_metadata::scaled_axis(a.input_self, a.out0, -1, "
                "a.input_self.element_size(), a.out0.element_size()) : "
                "(!a.out0.ndim() && a.input_self.element_size() == a.out0.element_size())")
        r.plan.dtype("out0", call("named_dtype", "a.out0.dtype()", "dtype"))
    elif op in {"min", "max"} and len(r.roles) == 2:
        r.shape("!a.out0.ndim()")
        r.types("self")
    else:
        return False
    return True


def _layout(r, op, overload):
    call = r.call
    if op in {"atleast_1d", "atleast_2d", "atleast_3d"}:
        rank = op[-2]
        if "self" in r.roles:
            r.shape(call("at_least", "self", "out0", rank))
            r.types("self")
        else:
            r.shape(call("at_least", "tensors", "out0", rank))
            r.plan.dtype("out0", call("corresponding", "tensors", "out0"))
    elif op in {"unbind", "split", "split_with_sizes", "chunk", "tensor_split", "dsplit", "vsplit", "hsplit"}:
        axis = {"dsplit": "2", "hsplit": "(a.input_self.ndim() == 1 ? 0 : 1)", "vsplit": "0"}.get(op, "dim")
        attr = next((k for k in ("indices", "sections", "split_size", "split_sizes", "chunks") if k in r.attrs), None)
        if not attr and op != "unbind":
            return False
        if op in {"dsplit", "hsplit", "vsplit"}:
            rank = {"dsplit": 3, "hsplit": 1, "vsplit": 2}[op]
            r.guard(f"a.input_self.ndim() >= {rank}")
            if attr == "sections":
                r.guard(f"v.param_sections > 0 && a.input_self.size({axis}) % v.param_sections == 0")
        by_sizes = attr in ("split_size", "split_sizes") and "vector" in r.plan.attrs["param_" + attr]
        mode = ("Unbind" if not attr else "Indices" if attr == "indices" else "Sizes" if by_sizes
                else "Sections" if attr == "sections" else "Chunk" if attr == "chunks" else "Split")
        r.shape(call("parts", "self", "out0", axis, "functional_metadata::Partition::" + mode,
                     attr or "0"))
        r.plan.dtype("out0", call("all_of_type", "out0", "a.input_self.dtype()"))
    elif op in {"repeat", "tile", "expand"}:
        r.shape(call("tile", "self", "out0", {"repeat": "repeats", "tile": "dims", "expand": "size"}[op],
                     str(op == "expand").lower(), str(op == "tile").lower()))
    elif op in {"narrow", "slice", "select", "unfold"}:
        if op == "narrow":
            start = "std::nullopt" if "start" in r.roles else "start"
            r.shape(call("narrow", "self", "out0", "dim", start, "length"))
        elif op == "slice" and "dim" in r.attrs:
            r.shape(call("slice", "self", "out0", "dim", "start", "end", "step"))
        elif op == "select" and "dim" in r.attrs:
            r.shape(call("select_extent", "self", "out0", "dim", "index"))
        elif op == "unfold":
            r.shape(call("unfold", "self", "out0", "dimension", "size", "step"))
        else:
            return False
        if "out0" not in r.plan.types:
            r.types("self")
    elif op in ("diag", "diagflat", "diag_embed", "diagonal"):
        r.shape(call("diagonal", "self", "out0", r.attrs.get("offset", "diagonal"),
                     r.attrs.get("dim1", "0"), r.attrs.get("dim2", "1"),
                     str(op == "diagflat").lower(), str(op == "diag_embed").lower(),
                     str(op == "diag").lower()))
    elif op in ("mT", "numpy_T", "movedim"):
        if op == "movedim":
            r.shape(call("move_dims", "self", "out0", "source", "destination"))
        else:
            r.shape(call("reverse", "self", "out0", str(op == "mT").lower()))
        r.types("self")
    elif op in ("pixel_shuffle", "pixel_unshuffle"):
        up = op == "pixel_shuffle"
        r.shape(call("pixel", "self", "out0", "upscale_factor" if up else "downscale_factor",
                     str(up).lower()))
    elif op == "sum_to_size":
        r.shape(call("extents", "out0", "size") + " && " + call("expandable", "out0", "self"))
        r.types("self")
    elif op in ("_foreach_pow", "meshgrid", "broadcast_tensors", "unflatten_dense_tensors") and "self" not in r.roles:
        role = "exponent" if op == "_foreach_pow" else "tensors"
        if op == "meshgrid":
            r.shape(call("meshgrid", role, "out0", r.attrs.get("indexing", '"ij"')))
        else:
            r.shape(call("parallel", role, "out0", str(op == "broadcast_tensors").lower()))
        r.plan.dtype("out0", call("corresponding", role, "out0"))
    elif op in ("vstack", "hstack", "dstack", "column_stack", "block_diag", "cartesian_prod",
                "flatten_dense_tensors", "_chunk_cat", "pad_sequence"):
        role = "sequences" if op == "pad_sequence" else "tensors"
        r.guard("!" + r.roles[role] + ".empty()")
        if op == "pad_sequence":
            r.shape(call("pad_list", role, "out0", "batch_first"))
        elif op == "_chunk_cat":
            r.shape(call("chunk_cat", role, "out0", "dim", "num_chunks"))
        else:
            r.shape(call("joined", role, "out0", "functional_metadata::Join::" + op))
        r.plan.dtype("out0", "a.out0.dtype() == " + r.roles[role] + ".front().dtype()")
    elif op == "combinations":
        r.shape(call("combinations", "self", "out0", "r", "with_replacement"))
        r.types("self")
    else:
        return False
    return True


def _spectral(r, op, functional):
    call = r.call
    if op in {"complex", "polar"}:
        x, y = list(r.roles)[:2]
        r.shape(call("pair_result", x, y, "out0"))
        r.types(x)
    elif op == "conj_physical":
        r.preserve("self")
    elif op in {"fft_fftfreq", "fft_rfftfreq"}:
        n = "v.param_n" if op == "fft_fftfreq" else "v.param_n/2+1"
        r.shape("v.param_n > 0 && a.out0.ndim() == 1 && functional_metadata::extent(" + n + ", a.out0.size(0))")
        r.selected(None)
    elif op == "stft":
        if "return_complex" in r.attrs:
            mode = bool(functional.get("complex_outputs"))
            r.guard("v.param_return_complex && " + ("" if mode else "!") + "*v.param_return_complex")
            r.plan.invalid_attrs["param_return_complex"] = not mode
        if "align_to_window" in r.attrs:
            r.guard("!v.param_center || !v.param_align_to_window")
        r.shape(call("frames", "self", "out0", "n_fft", "hop_length", "win_length", "center", "onesided",
                     r.attrs.get("align_to_window", "std::nullopt")))
        r.types("self")
    elif op.startswith(("fft_", "_fft_")) and "dim" in r.attrs:
        source = str(bool(functional.get("complex_inputs"))).lower()
        result = str(bool(functional.get("complex_outputs"))).lower()
        expand = op.startswith(("fft_hfft", "fft_irfft"))
        half = op.startswith(("fft_ihfft", "fft_rfft"))
        lengths = r.attrs.get("s", "std::nullopt")
        axes = "dim"
        if "n" in r.attrs:
            lengths = "functional_metadata::fft_length(v.param_n)"
            axes = "functional_metadata::Axes{v.param_dim}"
        r.shape(call("spectrum", "self", "out0", axes, lengths, source, result,
                     r.attrs.get("onesided", str(half).lower()), str(expand).lower(),
                     r.attrs.get("last_dim_size", "std::nullopt")))
        r.types("self")
    else:
        return False
    return True


def _matrix(r, op):
    call = r.call
    src = next(iter(r.roles))
    x = r.roles.get(src)
    arity = len(r.outputs)
    if op in {"linalg_norm", "linalg_vector_norm", "linalg_matrix_norm", "frobenius_norm", "nuclear_norm"}:
        r.shape(call("reduce", src, "out0", r.attrs.get("dim", "std::optional<std::int64_t>{}"), "keepdim"))
        if "dtype" in r.attrs:
            r.selected(src)
        else:
            r.types(src)
        return True
    if op not in {"logdet", "geqrf", "ormqr", "lu_unpack", "cholesky_solve", "vander"} and not (
            op.startswith(("linalg_", "_linalg_"))):
        return False

    def matrix(*suffixes, square=False):
        r.guard(f"{x}.ndim() >= 2")
        if square:
            r.guard(f"{x}.size({x}.ndim()-1) == {x}.size({x}.ndim()-2)")
        extents = {"R": f"{x}.size({x}.ndim()-2)", "C": f"{x}.size({x}.ndim()-1)",
                   "K": f"functional_metadata::minor_dimension({x})", "P": "2"}
        for key, suffix in zip(r.outputs, suffixes):
            dims = "{" + ",".join(extents[d] for d in suffix) + "}"
            r.shape(call("matrix_result", src, key, dims), key)

    if op in {"linalg_matrix_rank", "linalg_pinv"} and "atol" in r.roles:
        r.shape(call("matrix_tolerance", src, "out0", "atol", "rtol", str(op == "linalg_pinv").lower()))
        r.types(src if op == "linalg_pinv" else "Int64")
    elif op in {"logdet", "linalg_cond", "linalg_det", "linalg_slogdet", "_linalg_slogdet",
              "_linalg_det", "linalg_matrix_rank"}:
        if op.startswith("_"):
            matrix(*([""]*(arity - 2) + ["RC", "K"]), square=True)
            r.types(*([src]*(arity - 1) + ["Int32"]))
        else:
            matrix(*([""]*arity), square=op not in ("linalg_cond", "linalg_matrix_rank"))
            r.types("Int64" if op == "linalg_matrix_rank" else src)
    elif op in {"linalg_inv", "linalg_inv_ex", "linalg_householder_product"}:
        matrix("RC", "", square=op.startswith("linalg_inv"))
        r.types(*([src, "Int32"][:arity]))
    elif op in {"geqrf", "linalg_lu_factor", "linalg_lu_factor_ex", "linalg_ldl_factor", "linalg_ldl_factor_ex"}:
        matrix("RC", "K", "", square=op.startswith("linalg_ldl"))
        r.types(*([src] + ([src] if op == "geqrf" else ["Int32"]*(arity - 1))))
    elif op in {"linalg_lu", "lu_unpack"}:
        if op == "lu_unpack":
            r.guard("v.param_unpack_data && v.param_unpack_pivots")
            r.plan.invalid_attrs.update(param_unpack_data=False, param_unpack_pivots=False)
        matrix("RR", "RK", "KC")
        r.types(src)
    elif op in {"linalg_eig", "linalg_eigvals"}:
        matrix("CP", "RCP", square=True)
        r.types(src)
    elif op == "linalg_pinv":
        matrix("CR")
        r.types(src)
    elif op == "linalg_svdvals":
        matrix("K")
        r.types(src)
    elif op in ("linalg_qr", "linalg_svd"):
        r.shape(call("decomposition", src, "out0", "out1", "a.out2, v.param_full_matrices" if op == "linalg_svd" else "mode"))
        r.types(src)
    elif op in ("linalg_ldl_solve", "linalg_lu_solve", "linalg_solve", "linalg_solve_ex",
                "linalg_solve_triangular", "_linalg_solve_ex", "cholesky_solve"):
        a, b=("input2", "self") if op == "cholesky_solve" else (src, "B")
        vector_rhs = op in ("linalg_solve", "linalg_solve_ex", "_linalg_solve_ex")
        r.shape(call("solve", a, b, "out0", r.attrs.get("left", "true"), str(vector_rhs).lower()), "out0")
        if arity > 1:
            matrix_slots = ("RC", "K", "") if arity == 4 else ("",)
            r.guard(f"{x}.ndim() >= 2")
            for k, dims in zip(r.outputs[1:], matrix_slots):
                r.shape(call("matrix_result", a, k, "{" + ",".join([x + ".size(" + x + ".ndim()-1)"]*len(dims)) + "}"), k)
        r.types(*([a] + ([a] if arity == 4 else []) + ["Int32"]*(arity // 2)))
    elif op == "linalg_lstsq":
        r.shape(call("least_squares", "self", "b", "out0", "out1", "out2", "out3", "driver"))
        r.types(src, src, "Int64", src)
    elif op == "ormqr":
        r.preserve("input3")
    elif op == "linalg_multi_dot":
        r.shape(call("multi_dot", "tensors", "out0"))
        r.plan.dtype("out0", "a.out0.dtype() == a.input_tensors.front().dtype()")
    elif op == "linalg_cross":
        r.guard("a.input_self.ndim() && a.input_other.ndim() == a.input_self.ndim() && "
                "functional_metadata::axis(a.input_self, v.param_dim) && "
                "a.input_self.size(functional_metadata::normalize(a.input_self, v.param_dim)) == 3 && "
                "a.input_other.size(functional_metadata::normalize(a.input_other, v.param_dim)) == 3")
        r.shape(call("broadcast", "self", "other", "out0"))
        r.types(src)
    elif op == "linalg_vecdot":
        r.shape(call("vecdot", "x", "y", "out0", "dim"))
        r.types(src)
    elif op in ("vander", "linalg_vander"):
        r.shape(call("vander", "x", "out0", "N"))
        r.types(src)
    elif op == "linalg_tensorinv":
        r.shape(call("tensor_inverse", "self", "out0", "ind"))
        r.types(src)
    elif op == "linalg_tensorsolve":
        r.shape(call("tensor_solve", "self", "other", "out0", "dims"))
        r.types(src)
    else:
        return False
    return True


def _statistics(r, op):
    call = r.call
    role = next(iter(r.roles))
    if op == "eye":
        r.shape("a.out0.ndim() == 2 && functional_metadata::extent(v.param_n, a.out0.size(0)) && "
                "functional_metadata::extent(" + r.attrs.get("m", "v.param_n") + ", a.out0.size(1))")
        r.selected(None)
    elif op in ("tril_indices", "triu_indices"):
        r.shape(call("triangle", "out0", "row", "col", "offset", str(op == "triu_indices").lower()))
        if "dtype" in r.attrs:
            r.plan.dtype("out0", call("selected_dtype", "out0", "dtype", "DataType::kInt64"))
        else:
            r.types("Int64")
    elif op in ("corrcoef", "cov"):
        r.shape("a.input_self.ndim() <= 2 && (a.input_self.ndim() < 2 || a.input_self.size(0) <= 1 ? "
                "!a.out0.ndim() : functional_metadata::exactly(a.out0,{a.input_self.size(0),a.input_self.size(0)}))")
        r.types("self")
    elif op in ("quantile", "nanquantile"):
        r.shape(call("quantiles", "self", "out0", "dim", "keepdim", "&a.input_q" if "q" in r.roles else "nullptr"))
        r.types("self")
    elif op == "gradient":
        r.shape(call("gradient", "self", "out0", "dim", "edge_order"))
        r.plan.dtype("out0", call("all_of_type", "out0", "a.input_self.dtype()"))
    elif op == "histogram":
        r.shape(call("histogram", "out0", "out1", "bins"))
        r.types("self")
    elif op == "trapezoid":
        r.shape(call("reduce", "y", "out0", "dim", "false"))
        r.types("y")
    elif op in ("cumulative_trapezoid", "diff"):
        extra = ("n", "prepend", "append") if op == "diff" else ("1", "std::nullopt", "std::nullopt")
        r.shape(call("difference", role, "out0", "dim", *extra))
        r.types(role)
    elif "reduction" in r.attrs and ("loss" in op or op.startswith("binary_cross_entropy") or op == "kl_div"):
        r.guard("v.param_reduction >= 0 && v.param_reduction <= 2")
        if op.endswith("_backward"):
            r.preserve("self")
            return True
        if op.startswith(("cross_entropy", "nll_loss")):
            r.guard(call("categories", "self", "target"))
            shape = "a.out0.shape() == a.input_target.shape()" if op != "cross_entropy_loss" else (
                "functional_metadata::reduce(a.input_self,a.out0,"
                "std::int64_t(a.input_self.ndim() == 1 ? 0 : 1),false)")
        elif op == "ctc_loss":
            shape = "a.input_log_probs.ndim() == 3 ? functional_metadata::exactly(a.out0, {a.input_log_probs.size(1)}) : !a.out0.ndim()"
        elif op in ("multi_margin_loss", "cosine_embedding_loss"):
            shape = "a.out0.shape() == a.input_target.shape()"
        elif op.startswith("multilabel_margin_loss"):
            shape = "a.input_self.ndim() == 2 ? functional_metadata::exactly(a.out0, {a.input_self.size(0)}) : !a.out0.ndim()"
        elif op == "triplet_margin_loss":
            shape = "functional_metadata::reduce(a.input_anchor,a.out0,std::int64_t(-1),false)"
        else:
            shape = call("broadcast", role, "target", "out0")
        r.shape("v.param_reduction == 0 ? (" + shape + ") : !a.out0.ndim()", "out0")
        if "out1" in r.roles:
            r.shape("a.out1.shape() == a.input_target.shape()" if op.startswith("multilabel_margin_loss")
                    else "!a.out1.ndim()", "out1")
        r.types(role)
    else:
        return False
    return True


def _sequences(r, op):
    call = r.call
    if op in {"lstm", "rnn_relu", "rnn_tanh", "gru"} and "batch_first" in r.attrs:
        r.shape(call("recurrent", "input", "hx", "out0", "out1", "num_layers", "bidirectional",
                     "batch_first", "&a.out2" if op == "lstm" else "nullptr"))
        r.types("input")
    elif op in {"lstm_cell", "rnn_relu_cell", "rnn_tanh_cell", "gru_cell"}:
        gates = {"gru_cell": "3", "lstm_cell": "4"}.get(op, "1")
        r.shape(call("cell", "input", "hx", "w_ih", "w_hh", "out0", gates,
                     "&a.out1" if op == "lstm_cell" else "nullptr"))
        r.types("input")
    elif op in ("_thnn_differentiable_gru_cell_backward", "_thnn_differentiable_lstm_cell_backward"):
        x = "cx" if "cx" in r.roles else "hx"
        r.guard("a.input_input_bias && a.input_hidden_bias")
        r.shape("a.out0.shape() == a.input_input_gates.shape() && a.out1.shape() == a.input_hidden_gates.shape() && "
                f"a.out2.shape() == a.input_{x}.shape() && a.out3.shape() == a.input_input_bias->shape() && "
                "a.out4.shape() == a.input_hidden_bias->shape()")
        r.types(x)
    elif op in ("scaled_dot_product_attention", "_scaled_dot_product_attention_math"):
        r.shape(call("attention", "query", "key", "value", "out0", r.attrs.get("enable_gqa", "false"),
                     "&a.out1" if "out1" in r.roles else "nullptr"))
        r.types("query")
    elif op == "_transform_bias_rescale_qkv":
        r.shape(call("heads", "qkv", "qkv_bias", "num_heads", "out0") +
                " && a.out0.shape() == a.out1.shape() && a.out0.shape() == a.out2.shape()")
        r.types("qkv")
    elif op == "norm_except_dim":
        r.shape(call("except_axis", "v", "out0", "dim"))
        r.types("v")
    elif op in ("native_group_norm", "native_group_norm_backward"):
        backward = op.endswith("_backward")
        if backward:
            r.guard("v.param_output_mask == std::vector<bool>({true, true, true})")
        r.shape(call("group_statistics", "input", "out0", "out1", "out2", "N", "C", "HxW", "group",
                     str(backward).lower()))
        r.types("input")
    elif op in ("_native_batch_norm_legit_functional", "_batch_norm_with_update_functional"):
        update = op == "_batch_norm_with_update_functional"
        r.shape(call("batch_statistics", "input", "out0", "out1", "out2", "running_mean", "running_var",
                     "out4" if update else "out3", "out5" if update else "out4",
                     "&a.out3" if update else "nullptr"))
        stats = ["running_mean", "running_var"]
        r.types("input", *stats, *(["UInt8"] if update else []), *stats)
    elif op in ("fake_quantize_per_channel_affine_cachemask_backward",
                "fake_quantize_per_tensor_affine_cachemask_backward"):
        r.guard("::infini::ops::detail::is_boolean_dtype(a.input_mask.dtype()) && "
                "a.input_grad.shape() == a.input_mask.shape()")
        r.preserve("grad")
    elif op in ("_fake_quantize_per_tensor_affine_cachemask_tensor_qparams",
                "_fused_moving_avg_obs_fq_helper_functional"):
        r.guard("v.param_quant_min <= v.param_quant_max")
        r.shape("a.out0.shape() == a.input_self.shape() && a.out1.shape() == a.out0.shape()", "out0", "out1")
        stats = ["running_min", "running_max", "scale", "zero_point"] if len(r.outputs) > 2 else []
        for key, source in zip(r.outputs[2:], stats):
            r.shape(f"a.{key}.shape() == a.input_{source}.shape()", key)
        r.types("self", "Bool", *stats)
    else:
        return False
    return True
