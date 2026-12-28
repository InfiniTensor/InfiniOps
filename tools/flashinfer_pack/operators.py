"""Review optional FlashInfer launcher ABIs and emit portable test data."""
import copy
import math
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Match the entire typed ABI, including template order. In particular, an older
# prefill launcher without the token head scale flag is a different interface.
ATTENTION = {
    "attention/decode.cuh": """
        template <uint32_t HEAD_DIM, PosEncodingMode POS_ENCODING_MODE,
                  typename AttentionVariant, typename Params>
        cudaError_t SingleDecodeWithKVCacheDispatched(Params params,
            typename Params::DTypeO* tmp, cudaStream_t stream) {""",
    "attention/prefill.cuh": """
        template <uint32_t HEAD_DIM_QK, uint32_t HEAD_DIM_VO, PosEncodingMode POS_ENCODING_MODE,
                  bool USE_FP16_QK_REDUCTION, MaskMode MASK_MODE, bool USE_TOKEN_HEAD_SF,
                  typename AttentionVariant, typename Params>
        cudaError_t SinglePrefillWithKVCacheDispatched(Params params,
            typename Params::DTypeO* tmp, cudaStream_t stream) {""",
    "attention/default_decode_params.cuh": """
        SingleDecodeParams(DTypeQ* q, DTypeKV* k, DTypeKV* v, DTypeO* o,
        float* maybe_alibi_slopes, uint32_t seq_len, uint32_t num_qo_heads, uint32_t num_kv_heads,
        QKVLayout kv_layout, uint32_t head_dim, int32_t window_left, float logits_soft_cap,
        float sm_scale, float rope_scale, float rope_theta)""",
    "attention/default_prefill_params.cuh": """
        SinglePrefillParams(DTypeQ* q, DTypeKV* k, DTypeKV* v, uint8_t* maybe_custom_mask,
        DTypeO* o, float* lse, float* maybe_alibi_slopes, uint32_t num_qo_heads,
        uint32_t num_kv_heads, uint32_t qo_len, uint32_t kv_len, uint32_t q_stride_n,
        uint32_t q_stride_h, uint32_t kv_stride_n, uint32_t kv_stride_h, uint32_t head_dim,
        int32_t window_left, float logits_soft_cap, float sm_scale, float rope_scale, float rope_theta)""",
    "attention/variants.cuh": """
        template <bool use_custom_mask, bool use_sliding_window, bool use_logits_soft_cap, bool use_alibi>
        struct DefaultAttention : AttentionVariantBase {""",
}


def matches(root, required):
    for name, declaration in required.items():
        path = root / name
        if not path.is_file():
            return False
        text = re.sub(r"/\*.*?\*/|//[^\n]*", "", path.read_text(), flags=re.S)
        if "".join(declaration.split()) not in "".join(text.split()):
            return False
    return True


def attention_units(out, launchers):
    headers = ["attention.cuh"] + [fn + ".cuh" for fn in launchers]
    if any(fn in launchers for fn in ("paged_prefill", "ragged_prefill")):
        headers.append("batch.cuh")
    for header in headers:
        shutil.copy(HERE / header, out / header)
    for launcher in launchers:
        for d in (64, 128):
            for t in ("half", "__nv_bfloat16"):
                view = {"paged_decode": "PagedAttention", "paged_prefill": "BatchAttention",
                        "ragged_prefill": "BatchAttention"}.get(launcher, "DenseAttention")
                path = out / "providers" / f"{launcher}_{d}_{t.strip('_')}.cu"
                path.write_text(f'''#include "{launcher}.cuh"
namespace infini::ops::fi {{
template cudaError_t {launcher}<{d}, {t}>(cudaStream_t, {view}<{t}>);
}} // namespace infini::ops::fi
''')
    return headers


def rejected(example, name, outputs, **changes):
    bad = copy.deepcopy(example)
    stage = "execution" if any(isinstance(t, dict) and t.get("placement") == "host"
                               for t in changes.values()) else "contract"
    bad.update(name=name, expect_reject=stage, **changes)
    for key in outputs:
        bad[key]["expected"] = bad[key]["values"][:]
    return bad


def attention_samples():
    # Represent inputs exactly in FP16 and BF16. Compute an independent dense
    # reference with Python doubles and bottom-right causal alignment.
    def sample(q_len, kv_len, heads, kv_heads, d, causal, scale, dtype):
        def operand(n, h, seed):
            return dict(dtype=dtype, shape=[n, h, d],
                        values=[((seed * i + i // 7) % 19 - 9) / 16 for i in range(n*h*d)])

        def row(t, i, h):
            start = (i*t["shape"][1] + h)*d
            return t["values"][start:start+d]

        q = operand(q_len, heads, 11)
        k = operand(kv_len, kv_heads, 7)
        v = operand(kv_len, kv_heads, 3)
        result, logs = [], []
        for i in range(q_len):
            length = kv_len - q_len + i + 1 if causal else kv_len
            for h in range(heads):
                g = h // (heads // kv_heads)
                x = row(q, i, h)
                scores = [(scale or d ** -.5)*sum(a*b for a, b in zip(x, row(k, j, g)))
                          for j in range(length)]
                m = max(scores)
                weights = [math.exp(score - m) for score in scores]
                total = sum(weights)
                logs.append((m + math.log(total))/math.log(2))
                values = [row(v, j, g) for j in range(length)]
                result.extend(sum(a*b for a, b in zip(column, weights))/total for column in zip(*values))
        label = "decode" if q_len == 1 else "causal" if causal else "unmasked"
        # FA2 prefill sums quantized softmax weights in FP32, so even its
        # FP32 LSE has an input-precision rounding floor. Decode uses FP32.
        lse_tolerance = .001 if q_len == 1 or dtype == "float16" else 2**-8
        return dict(name=f"{label}_d{d}_{dtype}", attributes=dict(causal=causal, scale=scale),
                    query=q, key=k, value=v,
                    out=dict(shape=q["shape"], dtype=dtype, values=[0]*len(result),
                             expected=result, atol=.004 if dtype == "bfloat16" else .001),
                    log2_lse=dict(shape=[q_len, heads], dtype="float32", values=[0]*len(logs),
                                  expected=logs, atol=lse_tolerance))

    for dtype in ("float16", "bfloat16"):
        for d in (64, 128):
            yield sample(1, 5, 2, 1, d, True, 0., dtype)
            yield sample(3, 5, 2, 1, d, True, .25, dtype)
            yield sample(2, 3, 2, 2, d, False, 0., dtype)
    tiny = sample(1, 1, 1, 1, 64, False, 0., "float16")
    outputs = ("out", "log2_lse")
    yield rejected(tiny, "negative_scale", outputs, attributes={"scale": -1.})
    bad = rejected(tiny, "half_lse", outputs)
    bad["log2_lse"]["dtype"] = "float16"
    yield bad
    bad = rejected(tiny, "kv_length_mismatch", outputs)
    bad["value"]["shape"] = [2, 1, 32]
    yield bad
    bad = rejected(tiny, "mixed_precision", outputs)
    bad["key"]["dtype"] = "bfloat16"
    yield bad
    bad = rejected(tiny, "query_before_cache", outputs, attributes={"causal": True})
    for name in outputs + ("query",):
        bad[name]["shape"][0] = 2
        bad[name]["values"] *= 2
        if name in outputs:
            bad[name]["expected"] *= 2
    yield bad


def cases():
    yield ("attention/scaled_dot_product_attention_state",
           ["query", "key", "value", {"write": "out"}, {"write": "log2_lse"}],
           [dict(name="scale", type="float", default=0.), dict(name="causal", type="bool", default=False)],
           "Compute softmax(scale*QK^T)V and FP32 log2(sum(exp(scale*QK^T))) per query and head. "
           "Scale zero selects 1/sqrt(width). Inputs use [length,heads,width], grouped query heads "
           "share KV heads in consecutive groups. Causal query i sees keys j <= key_len-query_len+i.",
           list(attention_samples()))


def sampling_signature(symbol, args, dtype="T"):
    return (f"template <typename {dtype}, typename IdType> cudaError_t {symbol}(" + args +
            " bool deterministic, uint64_t* seed_arr, uint64_t seed_val, uint64_t* offset_arr,"
            " uint64_t offset_val, cudaStream_t stream = 0, uint32_t seed_stride = 0,"
            " uint32_t offset_stride = 0) {")


SAMPLE = [
    sampling_signature("SamplingFromProb", "T* probs, IdType* output, bool* valid, IdType* indices,"
                       "uint32_t batch_size, uint32_t d,"),
    sampling_signature("TopKSamplingFromProb", "T* probs, IdType* output, bool* valid, IdType* indices,"
                       "T* top_k_arr, uint32_t batch_size, uint32_t top_k_val, uint32_t d,"),
    sampling_signature("TopPSamplingFromProb", "T* probs, IdType* output, bool* valid, IdType* indices,"
                       "T* top_p_arr, uint32_t batch_size, T top_p_val, uint32_t d,"),
    sampling_signature("TopKTopPSamplingFromProb", "T* probs, IdType* top_k_arr, T* top_p_arr,"
                       "IdType* output, bool* valid, IdType* indices, uint32_t batch_size,"
                       "IdType top_k_val, T top_p_val, uint32_t d,"),
    sampling_signature("MinPSamplingFromProb", "T* probs, T* min_p_arr, IdType* output, bool* valid,"
                       "IdType* indices, uint32_t batch_size, float min_p_val, uint32_t d,"),
]
CHAIN = sampling_signature("ChainSpeculativeSampling",
                           "DType* draft_probs, IdType* draft_token_ids, DType* target_probs,"
                           "IdType* output_token_ids, IdType* output_accepted_token_num,"
                           "IdType* output_emitted_draft_token_num, uint32_t batch_size,"
                           "uint32_t num_speculative_tokens, uint32_t d,", dtype="DType")
PAGED = """template <typename DType, typename IdType>
    cudaError_t AppendPagedKVCache(paged_kv_t<DType, IdType> paged_kv, DType* append_key,
    DType* append_value, IdType* batch_indices, IdType* positions, uint32_t nnz,
    size_t append_k_stride_n, size_t append_k_stride_h, size_t append_v_stride_n, size_t append_v_stride_h,
    cudaStream_t stream = nullptr) {"""
PAGE_VIEW = """paged_kv_t(uint32_t num_heads, uint32_t page_size, uint32_t head_dim,
    uint32_t batch_size, QKVLayout layout, DType* k_data, DType* v_data, IdType* indices,
    IdType* indptr, IdType* last_page_len, IdType* rope_pos_offset = nullptr)"""
ADDITIONAL = {
    "sample_from_probs": ("sampling.cuh", SAMPLE),
    "chain_speculative_sampling": ("sampling.cuh", [CHAIN]),
    "scatter_paged_kv": ("page.cuh", [PAGED, PAGE_VIEW]),
}


def output(shape, expected, dtype="int32"):
    assert math.prod(shape) == len(expected)
    return dict(dtype=dtype, shape=shape, values=[0]*len(expected), expected=expected)


def host(name):
    return {"read": name, "placement": "host"}


def host_int(values, shape=None):
    return dict(dtype="int32", shape=shape or [len(values)], placement="host", values=values)


def sampling_cases():
    ids = [1, 3, 0]
    rows = [int(i == j) for j in ids for i in range(4)]
    controls = (("full", {}), ("top_k", {"top_k": 1}), ("nucleus", {"top_p": .5}),
                ("joint", {"top_k": 2, "top_p": .85}), ("relative", {"min_p": .6}))
    suite = []
    for name, attrs in controls:
        # Only keep a strict single winner. Seed-independent assertions avoid
        # prescribing an RNG implementation to other providers.
        probabilities = [(.875 if x else .125/3) for x in rows] if name not in ("full", "joint") else rows
        suite.append(dict(name=name, attributes=attrs, invocation=dict(seed=-3, offset=8),
                          probabilities=dict(dtype="float32", shape=[3, 4], values=probabilities),
                          out=output([3], ids), valid=output([3], [1]*3, "bool")))
    for label, attrs in (("too_many", {"top_k": 5}), ("zero_mass", {"top_p": 0.}),
                         ("negative_relative", {"min_p": -.5}), ("mixed", {"min_p": .4, "top_k": 2})):
        suite.append(rejected(suite[0], label, ("out", "valid"), attributes=attrs))
    suite.append(rejected(suite[0], "negative_offset", ("out", "valid"), invocation={"offset": -1}))
    yield ("sampling/sample_from_probs", ["probabilities", {"write": "out"}, {"write": "valid"}],
           [dict(name="top_k", type="int64_t", default=0), dict(name="top_p", type="float", default=1.),
            dict(name="min_p", type="float", default=0.)],
           "Sample one index per FP32 unit-mass probability row and return a validity flag. "
           "Zero k disables rank filtering. Apply nucleus mass and rank constraints jointly, or use "
           "a minimum probability relative to the row maximum alone. Inputs must be finite and nonnegative. "
           "RNG seed and nonnegative offset select a provider-specific deterministic stream.", suite)

    draft = [1, 0, 0, 0, 0, 1, 0, 0]*2
    target = draft[:8] + [0, 0, 1, 0] + [0, 0, 0, 1] + draft[4:8] + [1, 0, 0, 0]
    chain = dict(name="prefix_and_rejection", attributes={}, invocation=dict(seed=37, offset=2),
                 draft=dict(dtype="float32", shape=[2, 2, 4], values=draft),
                 token_ids=host_int([0, 1, 0, 1], [2, 2]),
                 target=dict(dtype="float32", shape=[2, 3, 4], values=target),
                 out=output([2, 3], [0, 1, 2, 3, -1, -1]),
                 accepted=output([2], [2, 1]), emitted=output([2], [2, 0]))
    outputs = ("out", "accepted", "emitted")
    for count in ("accepted", "emitted"):
        chain[count]["values"] = [7, 7]
    # The last proposal matches even though only the first belongs to the
    # accepted prefix. Check both counters and padding after the residual.
    middle = dict(name="middle_rejection", attributes={}, invocation=dict(seed=19, offset=0),
                  draft=dict(dtype="float32", shape=[1, 3, 4],
                             values=[0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0]),
                  token_ids=host_int([3, 2, 1], [1, 3]),
                  target=dict(dtype="float32", shape=[1, 4, 4],
                              values=[0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0]),
                  out=output([1, 4], [3, 0, -1, -1]),
                  accepted=output([1], [2]), emitted=output([1], [1]))
    yield ("sampling/chain_speculative_sampling", ["draft", host("token_ids"), "target",
           *[{"write": name} for name in outputs]], [],
           "Given draft probabilities [B,N,V], host int32 draft IDs [B,N] and target probabilities "
           "[B,N+1,V], accept the prefix by the target/draft ratio. Emit one residual (or bonus) "
           "sample, then pad with -1. Overwrite per-row counters for all accepted proposals and emitted "
           "prefix length. Finite nonnegative unit-mass rows required. IDs must be sampled from the draft. "
           "Use provider-specific deterministic sampling with invocation seed and nonnegative offset.",
           [chain, middle, rejected(chain, "invalid_token", outputs, token_ids=host_int([0, 4, 0, 1], [2, 2])),
            rejected(chain, "invalid_offset", outputs, invocation={"offset": -1})])


def page_cases():
    suite = []
    for dtype in ("float16", "bfloat16"):
        def values(sign):
            data = [sign*((j % 11)-5)/8 for j in range(3*64)]
            cache = [3.]*(4*2*64)
            expected = list(cache)
            for i, slot in enumerate([5, 0, 6]):
                expected[slot*64:(slot+1)*64] = data[i*64:(i+1)*64]
            return (dict(dtype=dtype, shape=[3, 1, 64], values=data),
                    dict(dtype=dtype, shape=[4, 2, 1, 64], values=cache, expected=expected))
        key, key_cache = values(1)
        value, value_cache = values(-1)
        suite.append(dict(name="permuted_pages_" + dtype, attributes={}, key=key, value=value,
                          key_cache=key_cache, value_cache=value_cache,
                          indices=host_int([2, 0, 3]), indptr=host_int([0, 2, 3]),
                          batch_ids=host_int([0, 0, 1]), positions=host_int([1, 2, 0])))
    for name, change in (
        ("invalid_batch", dict(batch_ids=host_int([0, 0, 2]))),
        ("invalid_position", dict(positions=host_int([1, 4, 0]))),
        ("negative_position", dict(positions=host_int([-1, 2, 0]))),
        ("invalid_indptr", dict(indptr=host_int([0, 4, 3]))),
        ("invalid_page", dict(indices=host_int([2, 0, 4]))),
        ("overlapping_slots", dict(indices=host_int([2, 0, 0]))),
    ):
        suite.append(rejected(suite[0], name, ("key_cache", "value_cache"), **change))
    yield ("attention/scatter_paged_kv",
           ["key", "value", *map(host, ("indices", "indptr", "batch_ids", "positions")),
            {"readwrite": "key_cache"}, {"readwrite": "value_cache"}], [],
           "Scatter [N,H,D] keys and values into disjoint [pages,page_size,H,D] caches. "
           "Host int32 CSR page indices and indptr locate each logical batch. Token batch_ids "
           "and positions address allocated slots, without changing sequence lengths. Reject duplicate "
           "physical writes. Preserve every other element. Host inputs stay alive and unchanged "
           "until stream completion.", suite)


PAGED_DECODE = {
    "attention/decode.cuh": """
        template <uint32_t HEAD_DIM, PosEncodingMode POS_ENCODING_MODE, typename AttentionVariant,
                  typename Params>
        cudaError_t BatchDecodeWithPagedKVCacheDispatched(Params params,
            typename Params::DTypeO* tmp_v, float* tmp_s, bool enable_pdl, cudaStream_t stream) {""",
    "attention/default_decode_params.cuh": """
        BatchDecodeParams(DTypeQ* q, IdType* q_rope_offset, paged_kv_t<DTypeKV, IdType> paged_kv,
        DTypeO* o, float* lse, float* maybe_alibi_slopes, uint32_t num_qo_heads, IdType q_stride_n,
        IdType q_stride_h, int32_t window_left, float logits_soft_cap, float sm_scale,
        float rope_scale, float rope_theta)""",
    "attention/variants.cuh": ATTENTION["attention/variants.cuh"],
    "page.cuh": PAGE_VIEW,
}


def paged_decode_cases():
    suite = []
    outputs = ("out", "log2_lse")
    for d in (64, 128):
        for dtype in ("float16", "bfloat16"):
            # Two requests share a physical prefix page. Poison the
            # unused tail so any accidental full-page reduction is visible.
            q = [1.]*(4*d)
            keys = [a for k in (1, 2, 3, 4, 5, 6, 7, 8) for a in [k / 8] + [0.]*(d-1)]
            values = [a for k in range(8) for a in [(k-3)/8]*d]
            result, logs = [], []
            for slots in ([4, 5, 0], [4, 5, 6, 7]):
                weights = [math.exp(keys[i*d]) for i in slots]
                total = sum(weights)
                result += [sum(values[i*d]*w for i, w in zip(slots, weights))/total]*(2*d)
                logs += [math.log2(total)]*2
            case = dict(name=f"shared_prefix_d{d}_{dtype}", attributes={"scale": 1.},
                        query=dict(dtype=dtype, shape=[2, 2, d], values=q),
                        key_cache=dict(dtype=dtype, shape=[4, 2, 1, d], values=keys),
                        value_cache=dict(dtype=dtype, shape=[4, 2, 1, d], values=values),
                        indices=host_int([2, 0, 2, 3]), indptr=host_int([0, 2, 4]),
                        last_page_len=host_int([1, 2]), out=output([2, 2, d], result, dtype),
                        log2_lse=output([2, 2], logs, "float32"))
            case["out"]["atol"] = .004 if dtype == "bfloat16" else .001
            case["log2_lse"]["atol"] = .001
            suite.append(case)
    for label, change in (("invalid_tail", dict(last_page_len=host_int([3, 1]))),
                          ("empty_request", dict(indptr=host_int([0, 0, 4]))),
                          ("invalid_index", dict(indices=host_int([2, -1, 2, 3])))):
        suite.append(rejected(suite[0], label, outputs, **change))
    yield ("attention/paged_decode_attention_state", ["query", "key_cache", "value_cache",
           host("indices"), host("indptr"), host("last_page_len"),
           {"write": "out"}, {"write": "log2_lse"}],
           [dict(name="scale", type="float", default=0.)],
           "One query [batch,heads,width] per nonempty CSR row of read-only KV pages "
           "[pages,page_size,kv_heads,width]. Reduce visible keys through the occupied last page. "
           "Grouped queries share consecutive KV heads. Return weighted values and FP32 base-two "
           "log sums. Scale zero selects 1/sqrt(width). All host metadata must stay live and "
           "unchanged until stream completion.", suite)


PAGED_PREFILL = {
    "attention/prefill.cuh": """
        template <bool SAME_KV_STRIDES, uint32_t CTA_TILE_Q, uint32_t HEAD_DIM_QK, uint32_t HEAD_DIM_VO,
                  PosEncodingMode POS_ENCODING_MODE, bool USE_FP16_QK_REDUCTION, MaskMode MASK_MODE,
                  bool USE_TOKEN_HEAD_SF, typename AttentionVariant, typename Params>
        cudaError_t BatchPrefillWithPagedKVCacheDispatched(Params params, typename Params::DTypeO* tmp_v,
            float* tmp_s, bool enable_pdl, cudaStream_t stream) {""",
    "attention/default_prefill_params.cuh": """
        BatchPrefillPagedParams(DTypeQ* q, paged_kv_t<DTypeKV, IdType> paged_kv,
            uint8_t* maybe_custom_mask, IdType* q_indptr, IdType* maybe_mask_indptr,
            IdType* maybe_q_rope_offset, DTypeO* o, float* lse, float* maybe_alibi_slopes,
            uint32_t num_qo_heads, IdType q_stride_n, IdType q_stride_h, int32_t window_left,
            float logits_soft_cap, float sm_scale, float rope_scale, float rope_theta)""",
    "attention/variants.cuh": ATTENTION["attention/variants.cuh"],
    "page.cuh": PAGE_VIEW,
}
RAGGED_PREFILL = {
    "attention/prefill.cuh": """
        template <uint32_t CTA_TILE_Q, uint32_t HEAD_DIM_QK, uint32_t HEAD_DIM_VO,
                  PosEncodingMode POS_ENCODING_MODE, bool USE_FP16_QK_REDUCTION, MaskMode MASK_MODE,
                  bool USE_TOKEN_HEAD_SF, typename AttentionVariant, typename Params>
        cudaError_t BatchPrefillWithRaggedKVCacheDispatched(Params params, typename Params::DTypeO* tmp_v,
            float* tmp_s, bool enable_pdl, cudaStream_t stream) {""",
    "attention/default_prefill_params.cuh": """
        BatchPrefillRaggedParams(DTypeQ* q, DTypeKV* k, DTypeKV* v, uint8_t* maybe_custom_mask,
            IdType* q_indptr, IdType* kv_indptr, IdType* maybe_mask_indptr, IdType* maybe_q_rope_offset,
            IdType* maybe_k_rope_offset, DTypeO* o, float* lse, float* maybe_alibi_slopes,
            uint32_t num_qo_heads, uint32_t num_kv_heads, uint32_t q_stride_n, uint32_t q_stride_h,
            uint32_t kv_stride_n, uint32_t kv_stride_h, int32_t window_left, float logits_soft_cap,
            float sm_scale, float rope_scale, float rope_theta)""",
    "attention/variants.cuh": ATTENTION["attention/variants.cuh"],
}


def batch_example(paged, width, dtype, causal, long=False):
    # Unique query values identify every output. The two requests share a
    # physical page only in the paged representation.
    lengths = (3, 33 if long else 2)
    kv_lengths = (3, 34 if long else 4)
    indices = [2, 0, 2] + list(range(3, 2 + kv_lengths[1] // 2))
    requests = ([4, 5, 0], [page * 2 + j for page in indices[2:] for j in range(2)])
    pages = max(indices) + 1
    heads = 2
    def key(i):
        return (i % 11 - 5) / 8
    def value(i):
        return (i % 13 - 4) / 8
    q = [((i % 9) - 4)/4 for i in range(sum(lengths)*heads)]
    physical = range(pages*2) if paged else [i for slots in requests for i in slots]
    shape = [pages, 2, 1, width] if paged else [sum(kv_lengths), 1, width]
    k = [x for i in physical for x in [key(i)] + [0.]*(width-1)]
    v = [value(i) for i in physical for _ in range(width)]
    result, logs = [], []
    for slots, length in zip(requests, lengths):
        for t in range(length):
            visible = slots[:len(slots)-length+t+1] if causal else slots
            for _ in range(heads):
                weights = [math.exp(q[len(logs)]*key(i)) for i in visible]
                result.extend([sum(value(i)*w for i, w in zip(visible, weights))/sum(weights)]*width)
                logs.append(math.log2(sum(weights)))
    case = dict(name=f"{'long' if long else 'batch'}_{'causal' if causal else 'full'}_d{width}_{dtype}",
                attributes=dict(scale=1., causal=causal),
                query=dict(dtype=dtype, shape=[sum(lengths), heads, width],
                           values=[x for a in q for x in [a]+[0.]*(width-1)]),
                query_offsets=host_int([0, lengths[0], sum(lengths)]),
                indptr=host_int([0, 2, len(indices)] if paged else [0, kv_lengths[0], sum(kv_lengths)]),
                out=output([sum(lengths), heads, width], result, dtype),
                log2_lse=output([sum(lengths), heads], logs, "float32"))
    case["key_cache" if paged else "key"] = dict(dtype=dtype, shape=shape[:], values=k)
    case["value_cache" if paged else "value"] = dict(dtype=dtype, shape=shape[:], values=v)
    if paged:
        case.update(indices=host_int(indices), last_page_len=host_int([1, 2]))
    case["out"]["atol"] = case["log2_lse"]["atol"] = .004 if dtype == "bfloat16" else .001
    return case


def batch_cases():
    for paged in (True, False):
        suite = [batch_example(paged, d, dt, c) for d in (64, 128)
                 for dt in ("float16", "bfloat16") for c in (True, False)]
        suite.append(batch_example(paged, 64, "float16", True, long=True))
        outputs = ("out", "log2_lse")
        for name, changes in [
                ("empty_query", dict(query_offsets=host_int([0, 0, 5]))),
                ("bad_terminal", dict(query_offsets=host_int([0, 3, 6]))),
                ("causal_prefix", dict(query_offsets=host_int([0, 4, 5]))),
                ("empty_keys", dict(indptr=host_int([0, 0, 4 if paged else 7])))]:
            suite.append(rejected(suite[0], name, outputs, **changes))
        signature = ["query", host("query_offsets"), host("indptr")]
        if paged:
            signature.extend(["key_cache", "value_cache", host("indices"), host("last_page_len")])
            suite.append(rejected(suite[0], "bad_tail", outputs, last_page_len=host_int([3, 1])))
            suite.append(rejected(suite[0], "bad_page", outputs, indices=host_int([2, 0, 2, 4])))
            layout = "CSR pages [pages,page_size,heads,width], with occupied final lengths"
        else:
            signature.extend(["key", "value"])
            layout = "concatenated token rows [tokens,heads,width]"
        bad = rejected(suite[0], "invalid_offsets_rank", outputs)
        bad["query_offsets"]["shape"] = [1, 3]
        suite.append(bad)
        signature.extend({"write": name} for name in outputs)
        name = "paged" if paged else "ragged"
        yield (f"attention/{name}_prefill_attention_state", signature,
               [dict(name="scale", type="float", default=0.), dict(name="causal", type="bool", default=False)],
               "Batched attention with host int32 query and KV offsets and nonempty requests. "
               f"KV storage uses {layout}. Consecutive query heads share one KV head. "
               "Apply bottom-right causal alignment per request if enabled. Scale zero means "
               "1/sqrt(width). Return weighted values and FP32 base-two log sums. Host controls "
               "remain immutable until stream completion.", suite)


ADDITIONAL.update({
    "sample_from_logits": ("sampling.cuh", [sampling_signature(
        "SamplingFromLogits", "T* logits, IdType* output, IdType* indices, uint32_t batch_size, uint32_t d,")]),
    "segment_pack_bits": ("quantization.cuh", ["""
        template <typename IdType> cudaError_t SegmentPackBits(bool* input, uint8_t* output,
        IdType* input_indptr, IdType* output_indptr, uint32_t batch_size,
        BitOrder bitorder, cudaStream_t stream) {"""]),
    "group_quantize_i8": ("quantization.cuh", ["""
        template <typename DTypeIn, typename DTypeOut>
        cudaError_t PerTokenGroupQuant8BitRegister(const DTypeIn* input, DTypeOut* output_q,
        float* output_s, int64_t num_groups, float eps, float min_8bit, float max_8bit,
        int64_t groups_per_row, int64_t scale_stride, bool column_major, bool scale_ue8m0,
        cudaStream_t stream) {""", "constexpr int kGroupSize = 128;"]),
})


def additional_cases():
    logits = dict(name="separated_rows", attributes={}, invocation=dict(seed=3, offset=12),
                  logits=dict(dtype="float32", shape=[2, 3], values=[-128, 128, 0, 256, 0, 1]),
                  out=output([2], [1, 0]))
    last = dict(name="negative_logits", attributes={}, invocation=dict(seed=5, offset=0),
                logits=dict(dtype="float32", shape=[1, 8], values=[-256] * 7 + [-1]),
                out=output([1], [7]))
    yield ("sampling/sample_from_logits", ["logits", {"write": "out"}], [],
           "Draw one categorical sample per finite FP32 logits row, returning int32 indices. "
           "Seed and nonnegative offset select a provider-specific deterministic sequence.",
           [logits, last, rejected(logits, "negative_offset", ("out",), invocation=dict(offset=-1))])

    masks = [1, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1]
    bits = [dict(name="little" if little else "big", attributes=dict(little_endian=little),
                 input=dict(dtype="bool", shape=[13], values=masks),
                 offsets=host_int([0, 3, 3, 13]), byte_offsets=host_int([0, 1, 1, 3]),
                 out=output([3], [5, 134, 2] if little else [160, 97, 64], "uint8"))
            for little in (True, False)]
    bits.append(rejected(bits[0], "bad_bytes", ("out",), byte_offsets=host_int([0, 1, 2, 3])))
    bits.append(rejected(bits[0], "bad_bits", ("out",), offsets=host_int([0, 3, 2, 13])))
    yield ("quantization/segment_pack_bits",
           ["input", host("offsets"), host("byte_offsets"), {"write": "out"}],
           [dict(name="little_endian", type="bool", default=False)],
           "Pack host-delimited segments of a bool vector into bytes. Round each segment up "
           "to whole bytes, with zero padding. Host int32 bit and byte offsets must stay live "
           "and unchanged until stream completion.", bits)

    quant = []
    for dtype in ("float16", "bfloat16"):
        x = [0.]*128 + [a * f for f in (.5, 1., 2.) for a in [127, -127, .5, -.5, 1.5, -1.5, 0, 8]*16]
        q = [0]*128 + [127, -127, 1, 0, 2, -1, 0, 8]*48
        quant.append(dict(name="ties_and_zero_"+dtype, attributes=dict(group_size=128, eps=.125),
                          input=dict(dtype=dtype, shape=[2, 256], values=x),
                          out=output([2, 256], q, "int8"), scales=output([2, 2], [.125/127, .5, 1, 2], "float32")))
    for name, change in [("zero_eps", dict(eps=0.)), ("incomplete_group", dict(group_size=129))]:
        quant.append(rejected(quant[0], name, ("out", "scales"), attributes=change))
    yield ("quantization/group_quantize_i8", ["input", {"write": "out"}, {"write": "scales"}],
           [dict(name="group_size", type="int64_t", default=128), dict(name="eps", type="float", default=1.e-6)],
           "For each contiguous group on the last axis of a finite matrix, compute the FP32 "
           "scale max(eps, max(abs(x))) / 127. Divide in FP32, clamp to [-127,127], "
           "and round to nearest integer with ties towards positive infinity.", quant)
