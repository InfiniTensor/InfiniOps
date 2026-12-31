"""Match reviewed FlashInfer CUDA template calls, independent of Python wheels."""
import hashlib
import json
import re


# The argument order matters even when several adjacent types are identical.
_NORM = "uint32_t batch_size,uint32_t d,uint32_t stride_input,uint32_t stride_"
_TAIL = ",float eps,bool enable_pdl,cudaStream_t stream"
_RMS = "T* input,T* weight,T* output," + _NORM + "output" + _TAIL
_ADD_RMS = "T* input,T* residual,T* weight," + _NORM + "residual" + _TAIL
_ACTIVATION = "typename T,float(*Activation)(const float&)"
_MAPPINGS = {
    "reduction/softmax": (
        "Tensor.out", "sampling", "OnlineSoftmax",
        "DType* logits,DType* output,uint32_t batch_size,uint32_t d,"
        "DType* temperature_arr,DType temperature_val,void* workspace_buffer,"
        "size_t workspace_buffer_size_in_bytes,bool enable_pdl,cudaStream_t stream"),
    "activation/silu_and_mul": (
        "PackedTensor.out", "activation", "act_and_mul_kernel",
        "T* out,const T* input,const int d"),
    "normalization/rms_norm": ("Tensor.weight.eps.out", "norm", "RMSNorm", _RMS),
    "normalization/grouped_rms_norm": ("Tensor.GroupWeight.out", "norm", "RMSNorm", _RMS),
    "normalization/fused_qk_rms_norm": (
        "Q.Kv.out", "norm", "QKRMSNorm",
        "T* input,T* weight,T* output,uint32_t batch_size,uint32_t num_heads,uint32_t d,"
        "uint32_t stride_input_n,uint32_t stride_input_h,uint32_t stride_output_n,"
        "uint32_t stride_output_h" + _TAIL),
    "normalization/fused_add_rms_norm": (
        "InplaceResidual.OptionalWeight", "norm", "FusedAddRMSNorm", _ADD_RMS),
    "normalization/rms_norm_residual_fp32": (
        "OptionalPost.TwoOutput", "norm", "FusedAddRMSNorm", _ADD_RMS),
    "normalization/layer_norm": (
        "Tensor.Weight.OptionalBias.out", "norm", "LayerNorm",
        "T* input,Tw* gemma,Tw* beta,T* out,uint32_t tokens,uint32_t hidden_dim,"
        "float eps,cudaStream_t stream"),
    "position/rotary_embedding": (
        "Positions.InplaceQuery.OptionalKey.PackedCache", "pos_enc",
        "BatchQKApplyRotaryPosIdsCosSinCache",
        "DType* q,DType* k,DType* q_rope,DType* k_rope,float* cos_sin_cache,IdType* pos_ids,"
        "uint32_t nnz,uint32_t num_qo_heads,uint32_t num_kv_heads,uint32_t rotary_dim,"
        "uint32_t head_dim,size_t q_stride_n,size_t q_stride_h,size_t k_stride_n,size_t k_stride_h,"
        "size_t q_rope_stride_n,size_t q_rope_stride_h,size_t k_rope_stride_n,size_t k_rope_stride_h,"
        "bool interleave,cudaStream_t stream"),
}


def catalog():
    return list(_MAPPINGS)


def _compatible(text, symbol, parameters, *, explicit_width=False):
    # A new or unrecognized API must go through review before being instantiated.
    text = re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.S)
    activation = symbol == "act_and_mul_kernel"
    result = r"__global__\s+(?:__launch_bounds__\(256\)\s+)?void" if activation else "cudaError_t"
    expected = {
        "act_and_mul_kernel": _ACTIVATION + (",uint32_t vec_size" if explicit_width else ""),
        "OnlineSoftmax": "typename DType",
        "TopPRenormProb": "typename DType",
        "RadixTopKRenormProbMultiCTA": "typename DType,typename IdType",
        "BatchQKApplyRotaryPosIds": "typename DType,typename IdType",
        "MergeState": "typename DTypeIn,typename DTypeO",
        "MergeStates": "typename DTypeIn,typename DTypeO",
        "LayerNorm": "typename T,typename Tw",
        "BatchQKApplyRotaryPosIdsCosSinCache": "typename DType,typename IdType",
    }.get(symbol, "typename T")
    pattern = rf"\btemplate\s*<([^<>]*)>\s*{result}\s+{symbol}\s*\(([^()]*)\)\s*\{{"
    for template, args in re.findall(pattern, text):
        template = re.sub(r"\bclass\b", "typename", template)
        if "".join(template.split()) != "".join(expected.split()):
            continue
        args = re.sub(r"\s*=\s*[^,]+", "", args).replace("__restrict__", "")
        if "".join(args.split()) == "".join(parameters.split()):
            return True
    return False


def _cutlass_silu(ctx, hashes):
    relative = "cutlass/epilogue/thread/activation.h"
    for base in (ctx.sdk, ctx.sdk.parent / "cutlass/include"):
        path = base / relative
        if not path.is_file():
            if base.is_dir():
                ancestor = path.parent
                while not ancestor.is_dir():
                    ancestor = ancestor.parent
                ctx.watch(ancestor)
            continue
        ctx.watch(path)
        data = path.read_bytes()
        hashes[relative] = hashlib.sha256(data).hexdigest()
        code = re.sub(r"/\*.*?\*/|//[^\n]*", "", data.decode("utf-8"), flags=re.S)
        # Require the device-callable scalar specialization. A vector-only
        # overload cannot serve the FlashInfer function-pointer callback.
        return bool(re.search(
            r"\bstruct\s+SiLu\s*\{[^{}]*CUTLASS_HOST_DEVICE\s+T\s+operator\s*\(\s*\)\s*"
            r"\(\s*T\s+const\s*&\s*\w+\s*\)\s*const\s*\{", code))
    return False


def _enable_pack_types(ctx, hashes):
    # Older reduction headers refer to the PackType declaration outside
    # ENABLE_FP8. The declaration itself lives behind that feature macro.
    relative = "trtllm/common/reduceKernelUtils.cuh"
    path = ctx.sdk / "flashinfer" / relative
    if not path.is_file():
        return False
    ctx.watch(path)
    data = path.read_bytes()
    hashes[relative] = hashlib.sha256(data).hexdigest()
    return b"typename PackType<" in data and b"ENABLE_FP8" not in data


def generate(ctx):
    sdk = ctx.sdk / "flashinfer"
    if ctx.device != "nvidia" or not sdk.is_dir():
        raise ValueError("Expected a CUDA SDK include directory containing flashinfer/")
    ctx.watch(sdk)
    hashes = ctx.metadata["headers_sha256"] = {}
    headers, names, keys = set(), [], []
    explicit_width = False
    for key, (overload, header, symbol, args) in _MAPPINGS.items():
        if not ctx.selected(key):
            continue
        name = key.split("/")[1]
        spec = json.loads((ctx.contracts / (key + ".json")).read_text(encoding="utf-8"))
        if (spec["id"], spec["version"], spec["overload"]) != ("infini." + name, 1, overload):
            raise ValueError(f"review FlashInfer binding for changed contract {key}")
        path = sdk / (header + ".cuh")
        if not path.is_file():
            ctx.skip(key, f"missing flashinfer/{path.name}")
            continue
        ctx.watch(path)
        data = path.read_bytes()
        hashes[path.name] = hashlib.sha256(data).hexdigest()
        source = data.decode("utf-8")
        if symbol == "act_and_mul_kernel":
            explicit_width = _compatible(source, symbol, args, explicit_width=True)
        if not (symbol == "act_and_mul_kernel" and explicit_width) and not _compatible(source, symbol, args):
            ctx.skip(key, f"no compatible CUDA signature for {symbol}")
            continue
        if symbol == "act_and_mul_kernel" and not _cutlass_silu(ctx, hashes):
            ctx.skip(key, "missing compatible CUTLASS scalar SiLu callback")
            continue
        headers.add(path.name)
        names.append(name)
        keys.append(key)
    if not keys:
        return

    if {"grouped_rms_norm", "fused_qk_rms_norm", "rms_norm_residual_fp32"}.intersection(names):
        # The joint row schedule consumes device math from the normalization SDK.
        math = sdk / "math.cuh"
        if math.is_file():
            ctx.watch(math)
            hashes[math.name] = hashlib.sha256(math.read_bytes()).hexdigest()
        ctx.metadata["normalization_schedule"] = "joint_rows"

    # Keep third-party definitions in a single translation unit. Only the
    # selected capabilities reference SDK symbols or generated contract types.
    lines = ['#include "bridge.cuh"']
    lines.extend(f"#include <infini/ops/contracts/{name}.h>" for name in names)
    if "norm.cuh" in headers and _enable_pack_types(ctx, hashes):
        ctx.metadata["requires_fp8_pack_types"] = True
        lines.append("#define ENABLE_FP8")
    lines.extend(f"#include <flashinfer/{header}>" for header in sorted(headers))
    if "silu_and_mul" in names:
        ctx.metadata["activation_launch"] = "explicit_width" if explicit_width else "scalar_tail"
        if explicit_width:
            lines.append("#define INFINIOPS_FI_EXPLICIT_VECTOR_WIDTH 1")
    lines.extend(f'#include "{name}.cuh"' for name in names)
    lines.extend(["", "struct FlashInferGenerated {",
                  "  static void publish(infini::ops::sdk::Registry &registry) {",
                  "    using namespace infini::ops::fi;"])
    for name in names:
        cls = "".join(w.capitalize() for w in name.split("_"))
        lines.append(f'    install<{cls}>(registry, "nvidia.flashinfer.{name}");')
    lines.extend(["  }", "};", "INFINIOPS_IMPLEMENTATION(GROUP, FlashInferGenerated)", ""])
    ctx.emit("flashinfer.cu", "\n".join(lines), keys)
