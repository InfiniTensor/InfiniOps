"""Generate the optional standalone FlashInfer CUDA extension package."""
import argparse
import copy
import hashlib
import json
import math
import re
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from generate_contracts import read_contract
from flashinfer_pack import operators
from generate_providers import load_adapter

ADAPTER = ROOT / "providers/nvidia/flashinfer/generated/provider_adapter.py"
DTYPES = ["float16", "bfloat16", "float32"]


def tensor(shape, values, *, output=False):
    assert math.prod(shape) == len(values)
    result = dict(shape=shape, dtype="float32", values=values)
    if output:
        result.update(expected=values, values=[0] * len(values), atol=1e-5)
    return result


def cases():
    bits = dict(shape=[9], dtype="bool", values=[1, 0, 1, 1, 0, 0, 0, 1, 1])
    yield ("quantization/pack_bits", ["input", {"write": "out"}],
           [dict(name="little_endian", type="bool", default=False)],
           "Pack consecutive bools into bytes. Start at bit 7 by default or bit 0 if "
           "little_endian. Fill unused bits in the last byte with zeros.",
           [dict(name="little" if little else "big", input=bits,
                 attributes=dict(little_endian=little),
                 out=dict(shape=[2], dtype="uint8", values=[0, 0], expected=expected))
            for little, expected in ((False, [177, 128]), (True, [141, 1]))])
    x = [-2, -1, 0, 1, 1, -1, 0.5, 2]
    gelu = []
    for approx in (False, True):
        def activation(z):
            t = math.tanh(math.sqrt(2 / math.pi) * (z + .044715 * z**3)) if approx else math.erf(z / math.sqrt(2))
            return z * (1 + t) / 2
        y = [activation(g) * u for g, u in zip(x[:4], x[4:])]
        gelu.append(dict(name="tanh" if approx else "exact", attributes=dict(approximate_tanh=approx),
                         input=tensor([1, 16], x[:4] * 2 + x[4:] * 2), out=tensor([1, 8], y * 2, output=True)))
    yield ("activation/gelu_and_mul", ["input", {"write": "out"}],
           [dict(name="approximate_tanh", type="bool", default=False)],
           "Split the last dimension into gate and value halves. Multiply GELU(gate) by value "
           "in FP32, rounding once. approximate_tanh selects the tanh approximation.", gelu)
    z = [a * (1 + b) / math.sqrt(1.5 + 1e-6) for a, b in zip(x[:4], x[4:])]
    rms = [dict(name="signed", attributes={}, input=tensor([1, 4], x[:4]),
                weight=tensor([4], x[4:]), out=tensor([1, 4], z, output=True))]
    # Six unit entries per eight elements and eps=1/4 make the first row's
    # inverse RMS exactly one. The second row exercises the zero input limit.
    for dtype, width in (("float16", 8), ("bfloat16", 16)):
        row = [-1, 0, 1, -1, 1, 1, 0, -1] * (width // 8)
        weights = [-1, 0, .5, -.5, -2, 1, .25, -.25] * (width // 8)
        zeros = [0] * width
        expected = [a * (1 + b) for a, b in zip(row, weights)] + zeros
        rms.append(dict(name="zero_row_" + dtype, attributes=dict(eps=.25),
                        input=dict(tensor([2, width], row + zeros), dtype=dtype),
                        weight=dict(tensor([width], weights), dtype=dtype),
                        out=dict(tensor([2, width], expected, output=True), dtype=dtype, atol=0)))
    yield ("normalization/rms_norm_offset", ["input", "weight", {"write": "out"}],
           [dict(name="eps", type="float", default=1e-6)],
           "Compute x*(1+weight)/sqrt(mean(x*x)+eps) in FP32 over the last axis. "
           "Weight is a matching vector. Epsilon is finite and positive.", rms)
    left = [float((i % 7) - 2) for i in range(64)]
    right = [float((i % 5) - 1) for i in range(64)]
    both = [(l + 2 * r) / 3 for l, r in zip(left, right)]
    common = dict(name="unequal_weights", attributes={}, out=tensor([1, 1, 64], both, output=True),
                  lse=tensor([1, 1], [math.log2(3)], output=True))
    semantics = ("Compute sum(v*exp2(s))/sum(exp2(s)) and log2(sum(exp2(s))) across states. "
                 "Scores and output log sums are FP32. Values share a floating dtype.")
    outputs = [{"write": "out"}, {"write": "lse"}]
    yield ("attention/merge_attention_state", ["left", "left_lse", "right", "right_lse", *outputs], [],
           semantics + " Two states, each with values [N,H,D] and scores [N,H].",
           [dict(**common, left=tensor([1, 1, 64], left), right=tensor([1, 1, 64], right),
                 left_lse=tensor([1, 1], [0]), right_lse=tensor([1, 1], [1]))])
    yield ("attention/merge_attention_states", ["values", "scores", *outputs], [],
           semantics + " Values [N,S,H,D] and scores [N,S,H]. Reduce along S.",
           [dict(**common, values=tensor([1, 2, 1, 64], left + right), scores=tensor([1, 2, 1], [0, 1]))])


# Optional headers vary independently across FlashInfer versions. Only expose
# contracts for which the SDK supplies the reviewed entry point.
OPTIONAL = {
    "top_p_renorm_probs": ("sampling.cuh", "TopPRenormProb",
        "DType* probs,DType* renormed_prob,float* top_p_arr,uint32_t batch_size,"
        "float top_p_val,uint32_t d,cudaStream_t stream"),
    "top_k_renorm_probs": ("topk.cuh", "RadixTopKRenormProbMultiCTA",
        "DType* probs,DType* renormed_prob,IdType* top_k_arr,uint32_t batch_size,"
        "uint32_t top_k_val,uint32_t vocab_size,RadixRowState* row_states_buffer,"
        "bool deterministic,cudaStream_t stream"),
    "rotary_embedding_from_positions": ("pos_enc.cuh", "BatchQKApplyRotaryPosIds",
        "DType* q,DType* k,DType* q_rope,DType* k_rope,IdType* pos_ids,uint32_t nnz,"
        "uint32_t num_qo_heads,uint32_t num_kv_heads,uint32_t rotary_dim,uint32_t head_dim,"
        "size_t q_stride_n,size_t q_stride_h,size_t k_stride_n,size_t k_stride_h,"
        "size_t q_rope_stride_n,size_t q_rope_stride_h,size_t k_rope_stride_n,size_t k_rope_stride_h,"
        "bool interleave,float rope_scale,float rope_theta,cudaStream_t stream"),
}


def optional_cases():
    for key, dtype, threshold, invalid, description in (
        ("k", "int64_t", 2, 0, "Keep the k largest probabilities including ties at the cutoff."),
        ("p", "float", .7, 1.5, "Keep the largest probabilities reaching mass p, including ties."),
    ):
        name = "top_" + key
        rows = [.1, .5, .3, .1, .25, .25, .25, .25]
        suite = []
        for label, value, expected in (
            ("ties", threshold, [0., .625, .375, 0.] + rows[4:]),
            ("full", 4 if key == "k" else 1., rows),
            ("invalid_threshold", invalid, rows),
        ):
            case = dict(name=label, attributes={name: value}, input=tensor([2, 4], rows),
                        out=tensor([2, 4], expected, output=True))
            if value == invalid:
                case["expect_reject"] = "contract"
                case["out"]["expected"] = case["out"]["values"][:]
            suite.append(case)
        yield ("sampling/" + name + "_renorm_probs", ["input", {"write": "out"}],
               [dict(name=name, type=dtype, default=threshold)],
               description + " Renormalize each row independently, zeroing discarded entries. "
               "Callers provide finite nonnegative unit-mass rows [batch, vocabulary].", suite)
    samples = []
    for interleave in (True, False):
        for dt in ("float16", "bfloat16"):
            def rotated(sign):
                x = [sign * ((i % 7) - 3) / 4 for i in range(128)]
                y = x[:]
                for i in range(32):
                    j, k = (2*i, 2*i+1) if interleave else (i, i+32)
                    angle = 2 * (10000 ** (-i / 32))
                    c, s = math.cos(angle), math.sin(angle)
                    y[64+j] = x[64+j]*c - x[64+k]*s
                    y[64+k] = x[64+k]*c + x[64+j]*s
                a = tensor([2, 1, 64], x)
                b = tensor([2, 1, 64], y, output=True)
                a["dtype"] = b["dtype"] = dt
                b["atol"] = .008 if dt == "bfloat16" else .001
                return a, b
            q, out = rotated(1)
            k, key_out = rotated(-1)
            samples.append(dict(name=("adjacent_" if interleave else "halves_") + dt,
                                query=q, key=k, out=out, key_out=key_out,
                                positions=dict(shape=[2], dtype="int32", values=[0, 2]),
                                attributes=dict(interleave=interleave)))
    yield ("position/rotary_embedding_from_positions",
           ["query", "key", "positions", {"write": "out"}, {"write": "key_out"}],
           [dict(name="interleave", type="bool", default=False),
            dict(name="scale", type="float", default=1.),
            dict(name="theta", type="float", default=10000.)],
           "Rotate Q and K [tokens, heads, width] without a cache or mutation. Pair adjacent "
           "features if interleave, otherwise pair halves. Pair i rotates by "
           "positions[token] / (scale * theta**(2*i/width)). Positions are Int32[tokens].", samples)


def generate(sdk, out):
    adapter, _ = load_adapter(ADAPTER)
    act = (sdk / "flashinfer/activation.cuh").read_text()
    _, _, symbol, params = adapter._MAPPINGS["activation/silu_and_mul"]
    explicit = adapter._compatible(act, symbol, params, explicit_width=True)
    if not explicit and not adapter._compatible(act, symbol, params):
        raise ValueError("unknown FlashInfer activation signature")
    norm = (sdk / "flashinfer/norm.cuh").read_text()
    if not adapter._compatible(norm, "GemmaRMSNorm", adapter._RMS):
        raise ValueError("unknown FlashInfer affine RMS signature")
    cascade = (sdk / "flashinfer/attention/cascade.cuh").read_text()
    shape = "uint32_t seq_len,uint32_t num_heads,uint32_t head_dim,cudaStream_t stream"
    for method, signature in (
        ("MergeState", "DTypeIn* v_a,float* s_a,DTypeIn* v_b,float* s_b,DTypeO* v_merged,"
                       "float* s_merged,"),
        ("MergeStates", "DTypeIn* v,float* s,DTypeO* v_merged,float* s_merged,uint32_t num_index_sets,"),
    ):
        if not adapter._compatible(cascade, method, signature + shape):
            raise ValueError(f"unknown FlashInfer {method} signature")
    bits = (sdk / "flashinfer/quantization.cuh").read_text()
    bits = re.sub(r"/\*.*?\*/|//[^\n]*", "", bits, flags=re.S)
    if ("cudaError_tPackBits(bool*input,uint8_t*output,int64_tnum_elements,"
            "BitOrderbitorder,cudaStream_tstream){") not in "".join(bits.split()):
        raise ValueError("unknown FlashInfer PackBits signature")
    files = ["activation.cuh", "norm.cuh", "attention/cascade.cuh", "quantization.cuh"]
    enabled, skipped = [], {}
    for name, (header, symbol, params) in OPTIONAL.items():
        path = sdk / "flashinfer" / header
        if not path.is_file() or not adapter._compatible(path.read_text(), symbol, params):
            skipped[name] = f"missing or incompatible {symbol}"
            continue
        files.append(header)
        enabled.append(name)
    attention = "scaled_dot_product_attention_state"
    if operators.matches(sdk / "flashinfer", operators.ATTENTION):
        files.extend(operators.ATTENTION)
        enabled.append(attention)
    else:
        skipped[attention] = "missing or incompatible dense attention launchers"
    launchers = ["decode", "prefill"] if attention in enabled else []
    batched = {}
    for fn, declarations in (("paged_decode", operators.PAGED_DECODE),
                             ("paged_prefill", operators.PAGED_PREFILL),
                             ("ragged_prefill", operators.RAGGED_PREFILL)):
        name = fn + "_attention_state"
        if operators.matches(sdk / "flashinfer", declarations):
            enabled.append(name)
            launchers.append(fn)
            files.extend(declarations)
            batched[name] = fn
        else:
            skipped[name] = "missing or incompatible " + fn + " launcher"
    for name, (header, declarations) in operators.ADDITIONAL.items():
        if all(operators.matches(sdk / "flashinfer", {header: decl}) for decl in declarations):
            enabled.append(name)
            files.append(header)
        else:
            skipped[name] = "missing or incompatible " + header + " API"
    hashes = {f: hashlib.sha256((sdk / "flashinfer" / f).read_bytes()).hexdigest() for f in files}
    (out / "providers").mkdir(parents=True, exist_ok=False)
    (out / "include/attention_pack").mkdir(parents=True, exist_ok=False)
    shutil.copy(HERE / "rules.h", out / "include/attention_pack")
    shutil.copy(HERE / "kernels.cuh", out)
    shutil.copy(ADAPTER.parent / "bridge.cuh", out)
    cpp, names = [], []
    for key, signature, attrs, semantics, positive in (*cases(), *optional_cases(), *operators.cases(),
                                                      *operators.sampling_cases(), *operators.page_cases(),
                                                      *operators.paged_decode_cases(), *operators.batch_cases(),
                                                      *operators.additional_cases()):
        if key.split("/")[-1] in skipped:
            continue
        name = key.split("/")[-1]
        if any(ROOT.glob(f"contracts/*/{name}.json")):
            raise ValueError(f"existing operator {name}")
        spec = dict(id="infini." + name, version=1, overload="Tensor.out", signature=signature,
                    attributes=attrs, dtypes=["bool", "uint8"] if name == "pack_bits" else DTYPES,
                    rule=dict(header="attention_pack/rules.h", version=1,
                              symbol="infini::ops::rules::attention_pack::" + name),
                    semantics=semantics, limits="Dense nonempty tensors and disjoint outputs.")
        if name == "group_quantize_i8":
            spec["dtypes"] = ["float16", "bfloat16", "float32", "int8"]
        if name == "segment_pack_bits":
            spec["dtypes"] = ["bool", "uint8", "int32"]
        if name in {"sample_from_probs", "chain_speculative_sampling", "sample_from_logits"}:
            spec["invocation"] = [dict(name=k, type="int64_t", default=0) for k in ("seed", "offset")]
            spec["dtypes"] = ["float32", "int32"] + (["bool"] if name == "sample_from_probs" else [])
        if name == "scatter_paged_kv":
            spec["dtypes"] = ["float16", "bfloat16", "int32"]
            spec["overload"] = "Tensor.inplace"
        if name in batched:
            spec["dtypes"] = ["float16", "bfloat16", "float32", "int32"]
        if name == attention:
            spec["dtypes"] = ["float16", "bfloat16", "float32"]
        if name == "rotary_embedding_from_positions":
            spec["dtypes"] = ["float16", "bfloat16", "int32"]
        if name in ("top_k_renorm_probs", "top_p_renorm_probs"):
            spec["dtypes"] = ["float32"]
        if name in {"merge_attention_state", "merge_attention_states"}:
            many = name == "merge_attention_states"
            sample = positive[0]
            if many:
                positive.clear()
            for dtype, tol in (("float16", .002), ("bfloat16", .016)):
                case = copy.deepcopy(sample)
                case["name"] += "_" + dtype
                for field in (("values", "out") if many else ("left", "right", "out")):
                    case[field]["dtype"] = dtype
                case["out"]["atol"] = tol
                positive.append(case)
        # The canonical runner's contract rejection means metadata-only.
        # Host-content failures are exercised separately against live buffers.
        dynamic = [c for c in positive if c.get("expect_reject") == "execution"]
        positive = [c for c in positive if c.get("expect_reject") != "execution"]
        if dynamic:
            path = out / "execution_tests" / (name + ".json")
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps(dynamic, sort_keys=True, allow_nan=False) + "\n")
        bad = copy.deepcopy(positive[0])
        bad.update(name="invalid_output_shape", expect_reject="contract")
        destination = next(t.get("write", t.get("readwrite")) for t in signature
                           if isinstance(t, dict) and ("write" in t or "readwrite" in t))
        target = bad[destination]
        target["shape"] = [1, *target["shape"]]
        for field in signature:
            if isinstance(field, dict) and ("write" in field or "readwrite" in field):
                t = bad[field.get("write", field.get("readwrite"))]
                t["expected"] = t["values"][:]
        suite = dict(contract=f"infini.{name}@1:{spec['overload']}", component=dict(format="tensor_cases"),
                     cases=[*positive, bad])
        for folder, doc in (("contracts", spec), ("suites", suite)):
            path = out / folder / (key + ".json")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(doc, sort_keys=True, allow_nan=False) + "\n")
        read_contract(out / "contracts" / (key + ".json"))
        cpp.append(f"#include <infini/ops/contracts/{name}.h>")
        names.append(name)
    for name in enabled:
        cpp.append("#define INFINIOPS_FI_" + name.upper())
    if explicit:
        cpp.append("#define INFINIOPS_FI_EXPLICIT_VECTOR_WIDTH")
    if (sdk / "flashinfer/trtllm/common/reduceKernelUtils.cuh").is_file():
        cpp.append("#define ENABLE_FP8")
    cpp.extend(['#include "kernels.cuh"', "struct FlashInferExtensions {",
                "  static void publish(infini::ops::sdk::Registry &registry) {",
                "    using namespace infini::ops::fi;"])
    for name in names:
        cls = "".join(w.capitalize() for w in name.split("_"))
        if name == "pack_bits":
            cpp.extend(['    auto p = infini::ops::sdk::source::make_provider<PackBits>("nvidia.flashinfer.pack_bits");',
                        '    p.device = infini::ops::Device::Type::kNvidia;',
                        '    registry.add<PackBits::Op>(std::move(p));'])
            continue
        cpp.append(f'    install<{cls}>(registry, "nvidia.flashinfer.{name}");')
    cpp.extend(["  }", "};", "INFINIOPS_IMPLEMENTATION(GROUP, FlashInferExtensions)", ""])
    (out / "providers/extensions.cu").write_text("\n".join(cpp))
    config = (HERE / "provider-package.cmake").read_text()
    if launchers:
        helpers = operators.attention_units(out, launchers)
        config = config.replace("PRIVATE_HEADERS ", "PRIVATE_HEADERS " + " ".join(helpers) + " ")
        config += """
target_compile_options(infiniops_package_flashinfer_extensions PRIVATE
  $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--expt-relaxed-constexpr>)
"""
    for rel, digest in hashes.items():
        config += f'''
file(SHA256 "${{INFINIOPS_FLASHINFER_INCLUDE}}/flashinfer/{rel}" _actual)
if(NOT _actual STREQUAL "{digest}")
  message(FATAL_ERROR "Regenerate the FlashInfer extension package for this SDK")
endif()
'''
    (out / "provider-package.cmake").write_text(config)
    (out / "manifest.json").write_text(json.dumps(dict(headers_sha256=hashes, generated=names, skipped=skipped)) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    generate(args.sdk, args.output)
