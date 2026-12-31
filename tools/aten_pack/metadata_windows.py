"""ATen spatial and contraction relations. Only schema roles and attributes are used."""
import re


def windows(r, op):
    call = r.call
    role = "self"
    pool = re.fullmatch(r"(avg|max)_pool([123])d", op)
    conv = re.fullmatch(r"conv(_transpose)?([123])d", op)
    pad = re.fullmatch(r"(reflection|replication)_pad([123])d", op)
    if pool:
        r.shape(call("pool", "self", "out0", pool[2], "kernel_size", "stride", "padding",
                     "dilation" if pool[1] == "max" else "{1}", "ceil_mode"))
        if "divisor_override" in r.attrs:
            r.guard("!v.param_divisor_override || *v.param_divisor_override != 0")
    elif pad or op in ("pad", "_pad_circular"):
        mode = {'replication': '"replicate"', 'reflection': '"reflect"'}[pad[1]] if pad else (
            "mode" if op == "pad" else '"circular"')
        r.shape(call("padded", "self", "out0", "padding" if pad else "pad", mode, pad[2] if pad else "0"))
    elif op in ("max_unpool2d", "max_unpool3d"):
        r.shape(call("unpool", "self", "indices", "out0", "output_size", op[-2]))
    elif op in ("im2col", "col2im"):
        if op == "col2im":
            r.guard("v.param_output_size.size() == 2")
        r.shape(call("columns", "self", "out0", "kernel_size", "stride", "padding", "dilation",
                     "output_size" if op == "col2im" else "{}"))
    elif op in ("affine_grid_generator", "affine_grid_generator_backward"):
        role = "theta" if "theta" in r.roles else "grad"
        r.shape(call("affine_grid", "theta", "out0", "size") if role == "theta" else
                call("affine_grid", "out0", "grad", "size"))
    elif op.startswith("grid_sampler"):
        role = "input"
        backward = op.endswith("_backward")
        dims = "2" if "_2d" in op else "3" if "_3d" in op else "0"
        condition = call("sampled_grid", "input", "grid", "grad_output" if backward else "out0",
                         "interpolation_mode", "padding_mode", dims)
        if backward:
            r.guard(condition + " && v.param_output_mask.size() == 2 && v.param_output_mask[0]")
            r.preserve("input", "grid")
            return True
        r.shape(condition)
    elif op == "conv_tbc_backward":
        r.guard(call("time_convolution", "input", "weight", "bias", "self", "pad"))
        r.preserve("input", "weight", "bias")
        return True
    elif op == "conv_tbc":
        r.shape(call("time_convolution", "self", "weight", "bias", "out0", "pad"))
    elif op == "_convolution_double_backward":
        r.guard(call("convolution", "self", "weight", "std::nullopt", "gO", "stride", "padding",
                     "dilation", "groups", "transposed", "output_padding", "0"))
        r.guard("v.param_output_mask == std::vector<bool>({true, true, true})")
        r.preserve("gO", "self", "weight")
        return True
    elif conv or op in ("_conv_depthwise2d", "_convolution_mode"):
        depth = op == "_conv_depthwise2d"
        role = "self" if depth else "input"
        if depth:
            r.guard("a.input_self.ndim() == 4 && v.param_kernel_size.size() == 2 && "
                    "a.input_weight.ndim() == 4 && v.param_kernel_size[0] == a.input_weight.size(2) && "
                    "v.param_kernel_size[1] == a.input_weight.size(3)")
        r.shape(call("convolution", role, "weight", "bias", "out0", "stride", "padding", "dilation",
                     "a.input_self.size(1)" if depth else "groups", "true" if conv and conv[1] else "false",
                     "output_padding" if conv and conv[1] else "{0}", conv[2] if conv else "0"))
    else:
        return False
    r.types(role)
    return True


def contractions(r, op):
    call = r.call
    role = "self"
    if op in ("addbmm", "baddbmm", "_addmm_activation", "addmv", "addr", "outer"):
        inputs = {"addbmm": ("batch1", "batch2"), "baddbmm": ("batch1", "batch2"),
                  "_addmm_activation": ("mat1", "mat2"), "addmv": ("mat", "vec"),
                  "addr": ("vec1", "vec2"), "outer": ("self", "vec2")}
        left, right = inputs[op]
        if op != "outer":
            r.guard(call("expandable", "self", "out0"))
            if op != "addr":
                r.guard(f"a.input_self.dtype() == {r.roles[left]}.dtype()")
        r.shape(call("matrix_product", left, right, "out0", "true" if op == "addbmm" else "false",
                     str({"addbmm": 3, "baddbmm": 3, "_addmm_activation": 2, "addmv": 2}.get(op, 1)),
                     str({"addbmm": 3, "baddbmm": 3, "_addmm_activation": 2}.get(op, 1))))
        role = left
    elif op == "bilinear":
        role = "input1"
        r.shape(call("bilinear", "input1", "input2", "weight", "bias", "out0"))
    elif op in ("cdist", "_euclidean_dist", "_cdist_backward"):
        role = "x1"
        if op == "_cdist_backward":
            r.guard(call("distances", "x1", "x2", "cdist") + " && " + call("same", "grad", "cdist"))
            r.guard("v.param_p >= 0")
            r.shape(call("distances", "x1", "x2", "out0", "true"))
            r.types("x1")
            return True
        r.shape(call("distances", "x1", "x2", "out0"))
        if "p" in r.attrs:
            r.guard("v.param_p >= 0 && (!v.param_compute_mode || "
                    "(*v.param_compute_mode >= 0 && *v.param_compute_mode <= 2))")
    elif op in ("pdist", "_pdist_backward"):
        r.guard("v.param_p >= 0")
        if op == "pdist":
            r.shape(call("pdist", "self", "out0"))
        else:
            r.guard(call("pdist", "self", "pdist") + " && " + call("same", "grad", "pdist"))
            r.preserve("self")
            return True
    elif op in ("cosine_similarity", "pairwise_distance"):
        role = "x1"
        r.shape(call("vector_reduction", "x1", "x2", "out0", "dim" if "dim" in r.attrs else "-1",
                     "keepdim" if "keepdim" in r.attrs else "false"))
    elif op == "_compute_linear_combination":
        role = "input"
        r.shape(call("linear_combination", "input", "coefficients", "out0"))
    elif op == "_trilinear":
        role = "i1"
        r.shape(call("trilinear", "i1", "i2", "i3", "out0", "expand1", "expand2", "expand3",
                     "sumdim", "unroll_dim"))
    elif op == "einsum":
        r.shape(call("einsum", "tensors", "equation", "path", "out0"))
        r.plan.dtype("out0", "!a.input_tensors.empty() && a.out0.dtype() == a.input_tensors.front().dtype()")
        return True
    elif op in ("kron", "inner"):
        r.shape(call(op, "self", "other", "out0"))
    elif op == "tensordot":
        r.shape(call("contract_axes", "self", "other", "out0", "dims_self", "dims_other"))
    else:
        return False
    r.types(role)
    return True
