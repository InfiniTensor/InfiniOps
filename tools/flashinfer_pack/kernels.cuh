#pragma once

#include "bridge.cuh"
#include <cutlass/epilogue/thread/activation.h>
#include <flashinfer/activation.cuh>
#include <flashinfer/attention/cascade.cuh>
#include <flashinfer/norm.cuh>
#include <flashinfer/quantization.cuh>

#ifdef INFINIOPS_FI_SCATTER_PAGED_KV
#include <flashinfer/page.cuh>
#endif
#if defined(INFINIOPS_FI_SAMPLE_FROM_LOGITS) || defined(INFINIOPS_FI_TOP_P_RENORM_PROBS) || defined(INFINIOPS_FI_SAMPLE_FROM_PROBS) || defined(INFINIOPS_FI_CHAIN_SPECULATIVE_SAMPLING)
#include <flashinfer/sampling.cuh>
#endif
#ifdef INFINIOPS_FI_TOP_K_RENORM_PROBS
#include <flashinfer/topk.cuh>
#endif
#ifdef INFINIOPS_FI_ROTARY_EMBEDDING_FROM_POSITIONS
#include <flashinfer/pos_enc.cuh>
#endif

#if defined(INFINIOPS_FI_SCALED_DOT_PRODUCT_ATTENTION_STATE) || defined(INFINIOPS_FI_PAGED_DECODE_ATTENTION_STATE) || defined(INFINIOPS_FI_PAGED_PREFILL_ATTENTION_STATE) || defined(INFINIOPS_FI_RAGGED_PREFILL_ATTENTION_STATE)
#include "attention.cuh"
#endif

namespace infini::ops::fi {
#ifdef INFINIOPS_FI_SAMPLE_FROM_PROBS
struct SampleFromProbs {
  using Op = contracts::SampleFromProbs;
  static constexpr bool pure = true;
  static DataType dtype(const Op::Args &a) { return a.probabilities.dtype(); }
  static Support accepts(const Op::Args &, const Op::Attrs &) { return Support::Yes(); }
  template <class T>
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &v) {
    using namespace flashinfer::sampling;
    const uint32_t rows = a.probabilities.size(0), columns = a.probabilities.size(1);
    auto *p = ptr<float>(a.probabilities);
    auto *out = ptr<int32_t>(a.out);
    auto *valid = ptr<bool>(a.valid);
    if (v.min_p > 0)
      return check(MinPSamplingFromProb<float, int32_t>(p, nullptr, out, valid, nullptr, rows,
                   v.min_p, columns, true, nullptr, a.seed, nullptr, a.offset, stream));
    if (v.top_k && v.top_p < 1)
      return check(TopKTopPSamplingFromProb<float, int32_t>(p, nullptr, nullptr, out, valid,
                   nullptr, rows, v.top_k, v.top_p, columns, true, nullptr, a.seed,
                   nullptr, a.offset, stream));
    if (v.top_k)
      return check(TopKSamplingFromProb<float, int32_t>(p, out, valid, nullptr, nullptr,
                   rows, v.top_k, columns, true, nullptr, a.seed, nullptr, a.offset, stream));
    if (v.top_p < 1)
      return check(TopPSamplingFromProb<float, int32_t>(p, out, valid, nullptr, nullptr,
                   rows, v.top_p, columns, true, nullptr, a.seed, nullptr, a.offset, stream));
    check(SamplingFromProb<float, int32_t>(p, out, valid, nullptr, rows, columns,
          true, nullptr, a.seed, nullptr, a.offset, stream));
  }
};
#endif

#if defined(INFINIOPS_FI_SEGMENT_PACK_BITS) || defined(INFINIOPS_FI_CHAIN_SPECULATIVE_SAMPLING) || defined(INFINIOPS_FI_SCATTER_PAGED_KV) || defined(INFINIOPS_FI_PAGED_DECODE_ATTENTION_STATE) || defined(INFINIOPS_FI_PAGED_PREFILL_ATTENTION_STATE) || defined(INFINIOPS_FI_RAGGED_PREFILL_ATTENTION_STATE)
// Host control storage stays live and immutable until caller stream completion.
// The destination is a view into the validated per-invocation device workspace.
inline int32_t *stage_indices(cudaStream_t stream, int32_t *&cursor, const Tensor &input) {
  auto *dest = cursor;
  check(cudaMemcpyAsync(dest, input.data(), input.numel() * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream));
  cursor += input.numel();
  return dest;
}
#endif

#ifdef INFINIOPS_FI_SAMPLE_FROM_LOGITS
struct SampleFromLogits {
  using Op = contracts::SampleFromLogits;
  static constexpr bool pure = true;
  static DataType dtype(const Op::Args &a) { return a.logits.dtype(); }
  static Support accepts(const Op::Args &, const Op::Attrs &) { return Support::Yes(); }
  template <class T>
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &) {
    check(flashinfer::sampling::SamplingFromLogits<float, int32_t>(
        ptr<float>(a.logits), ptr<int32_t>(a.out), nullptr, a.logits.size(0), a.logits.size(1),
        true, nullptr, a.seed, nullptr, a.offset, stream));
  }
};
#endif
#ifdef INFINIOPS_FI_SEGMENT_PACK_BITS
struct SegmentPackBits {
  using Op = contracts::SegmentPackBits;
  static constexpr bool pure = true;
  static DataType dtype(const Op::Args &a) { return a.input.dtype(); }
  static Support accepts(const Op::Args &, const Op::Attrs &) { return Support::Yes(); }
  static std::size_t workspace_bytes(const Op::Args &a) { return sizeof(int32_t) * 2 * a.offsets.numel(); }
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &v, void *workspace,
                     std::size_t) {
    auto *cursor = static_cast<int32_t *>(workspace);
    auto *bits = stage_indices(stream, cursor, a.offsets);
    auto *bytes = stage_indices(stream, cursor, a.byte_offsets);
    using flashinfer::quantization::BitOrder;
    check(flashinfer::quantization::SegmentPackBits(ptr<bool>(a.input), ptr<uint8_t>(a.out),
          bits, bytes, a.offsets.numel() - 1, v.little_endian ? BitOrder::kLittle : BitOrder::kBig, stream));
  }
};
#endif
#ifdef INFINIOPS_FI_GROUP_QUANTIZE_I8
struct GroupQuantizeI8 {
  using Op = contracts::GroupQuantizeI8;
  static constexpr bool pure = true;
  static DataType dtype(const Op::Args &a) { return a.input.dtype(); }
  static Support accepts(const Op::Args &, const Op::Attrs &v) {
    if (v.group_size != 128)
      return Support::No("FlashInfer register quantization supports groups of 128");
    return Support::Yes();
  }
  template <class T>
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &v) {
    if constexpr (sizeof(T) == 2)
      check(flashinfer::quantization::PerTokenGroupQuant8BitRegister(
          ptr<T>(a.input), ptr<int8_t>(a.out), ptr<float>(a.scales), a.scales.numel(),
          v.eps, -127.f, 127.f, a.scales.size(1), a.scales.size(1), false, false, stream));
    else
      throw std::invalid_argument("register quantization needs 16-bit inputs");
  }
};
#endif

#ifdef INFINIOPS_FI_CHAIN_SPECULATIVE_SAMPLING
struct ChainSpeculativeSampling {
  using Op = contracts::ChainSpeculativeSampling;
  static constexpr bool pure = true;
  static DataType dtype(const Op::Args &a) { return a.draft.dtype(); }
  static Support accepts(const Op::Args &, const Op::Attrs &) { return Support::Yes(); }
  static std::size_t workspace_bytes(const Op::Args &a) {
    return sizeof(int32_t)*a.token_ids.numel();
  }
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &, void *workspace,
                     std::size_t) {
    auto *cursor = static_cast<int32_t *>(workspace);
    auto *ids = stage_indices(stream, cursor, a.token_ids);
    // The SDK accumulates these counters, whereas the contract overwrites.
    for (const auto *t : {&a.accepted, &a.emitted})
      check(cudaMemsetAsync(ptr<int32_t>(*t), 0, sizeof(int32_t)*t->numel(), stream));
    check(flashinfer::sampling::ChainSpeculativeSampling(
          ptr<float>(a.draft), ids, ptr<float>(a.target), ptr<int32_t>(a.out),
          ptr<int32_t>(a.accepted), ptr<int32_t>(a.emitted), a.draft.size(0), a.draft.size(1),
          a.draft.size(2), true, nullptr, a.seed, nullptr, a.offset, stream));
  }
};
#endif

#ifdef INFINIOPS_FI_SCATTER_PAGED_KV
struct ScatterPagedKv {
  using Op = contracts::ScatterPagedKv;
  static constexpr bool pure = false;
  static DataType dtype(const Op::Args &a) { return a.key.dtype(); }
  static Support accepts(const Op::Args &a, const Op::Attrs &) {
    const auto d = a.key.size(2);
    if (d != 64 && d != 128 && d != 256 && d != 512)
      return Support::No("unsupported page head width");
    if (a.key.size(1) > 1024 / (d / std::max<std::size_t>(8, d / 32)) ||
        a.indices.size(0) > INT_MAX / a.key_cache.size(1))
      return Support::No("page launch dimensions or index arithmetic exceed SDK limits");
    return Support::Yes();
  }
  static std::size_t workspace_bytes(const Op::Args &a) {
    return sizeof(int32_t)*(a.indices.numel() + a.indptr.numel() + 2*a.positions.numel());
  }
  template <class T>
  static void dispatch(cudaStream_t stream, const Op::Args &a, int32_t *cursor) {
    using namespace flashinfer;
    auto *indices = stage_indices(stream, cursor, a.indices);
    auto *offsets = stage_indices(stream, cursor, a.indptr);
    auto *batch = stage_indices(stream, cursor, a.batch_ids);
    auto *positions = stage_indices(stream, cursor, a.positions);
    const auto d = a.key.size(2), h = a.key.size(1);
    paged_kv_t<T, int32_t> pages(h, a.key_cache.size(1), d, a.indptr.size(0) - 1,
                                QKVLayout::kNHD, ptr<T>(a.key_cache), ptr<T>(a.value_cache),
                                indices, offsets, nullptr);
    check(AppendPagedKVCache(pages, ptr<T>(a.key), ptr<T>(a.value), batch, positions,
                             a.key.size(0), h*d, d, h*d, d, stream));
  }
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &, void *workspace,
                     std::size_t) {
    auto *cursor = static_cast<int32_t *>(workspace);
    if (dtype(a) == DataType::kFloat16)
      return dispatch<half>(stream, a, cursor);
    dispatch<__nv_bfloat16>(stream, a, cursor);
  }
};
#endif

inline Support decode_group(std::size_t g) {
  if (g != 1 && g != 2 && g != 3 && g != 4 && g != 6 && g != 8 && g != 16)
    return Support::No("unsupported decode group size");
  return Support::Yes();
}

#if defined(INFINIOPS_FI_PAGED_PREFILL_ATTENTION_STATE) || defined(INFINIOPS_FI_RAGGED_PREFILL_ATTENTION_STATE)
// Row r starts at r + floor(offset[r]*group/tile). The difference between
// adjacent starts always accommodates ceil(length*group/tile), with at most
// one disabled slot. This avoids a host scheduler or device prefix scan.
__global__ void batch_schedule(const int32_t *q, unsigned group, unsigned n,
                               int32_t *request, int32_t *qt, int32_t *kt,
                               bool *valid, int32_t *chunk) {
  const unsigned r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= n)
    return;
  const unsigned begin = r + unsigned(q[r]) * group / query_tile;
  const unsigned end = r + 1 + unsigned(q[r+1]) * group / query_tile;
  const unsigned span = unsigned(q[r+1] - q[r]) * group;
  for (unsigned i = begin; i < end; ++i) {
    request[i] = r;
    qt[i] = i - begin;
    kt[i] = 0;
    valid[i] = (i - begin) * query_tile < span;
  }
  if (!r)
    *chunk = 1;
}

template <class Contract, bool Paged> struct BatchPrefill {
  using Op = Contract;
  using Args = typename Op::Args;
  using Attrs = typename Op::Attrs;
  static constexpr bool pure = true;
  static DataType dtype(const Args &a) { return a.query.dtype(); }
  static const Tensor &keys(const Args &a) {
    if constexpr (Paged)
      return a.key_cache;
    else
      return a.key;
  }
  static Support accepts(const Args &a, const Attrs &) {
    const auto d = a.query.size(2);
    if ((d != 64 && d != 128) || keys(a).size(-2) > 65535)
      return Support::No("unsupported head dimension or grid");
    if constexpr (Paged)
      if (a.indices.size(0) > INT_MAX / a.key_cache.size(1))
        return Support::No("expanded page offsets exceed the SDK index range");
    return Support::Yes();
  }
  static unsigned blocks(const Args &a) {
    return a.indptr.numel() - 1 + a.query.size(0) * (a.query.size(1) / keys(a).size(-2)) / query_tile;
  }
  static std::size_t workspace_bytes(const Args &a) {
    auto words = a.indptr.numel() + a.query_offsets.numel() + 3 * std::size_t(blocks(a)) + 1;
    if constexpr (Paged)
      words += a.indices.numel() + a.last_page_len.numel();
    return sizeof(int32_t) * words + sizeof(bool) * blocks(a);
  }
  template <class T>
  static void dispatch(cudaStream_t stream, const Args &a, const Attrs &v, int32_t *cursor) {
    BatchAttention<T> p{};
    p.query = ptr<T>(a.query);
    p.keys = ptr<T>(keys(a));
    p.out = ptr<T>(a.out);
    p.log2_lse = ptr<float>(a.log2_lse);
    p.q_ptr = stage_indices(stream, cursor, a.query_offsets);
    p.kv_ptr = stage_indices(stream, cursor, a.indptr);
    if constexpr (Paged) {
      p.values = ptr<T>(a.value_cache);
      p.indices = stage_indices(stream, cursor, a.indices);
      p.last = stage_indices(stream, cursor, a.last_page_len);
      p.page_size = a.key_cache.size(1);
    } else {
      p.values = ptr<T>(a.value);
    }
    const unsigned d = a.query.size(2);
    p.scale = v.scale ? v.scale : 1.f / std::sqrt(float(d));
    p.causal = v.causal;
    p.rows = a.indptr.numel() - 1;
    p.query_heads = a.query.size(1);
    p.kv_heads = keys(a).size(-2);
    p.blocks = blocks(a);
    p.request = cursor;
    p.q_tile = p.request + p.blocks;
    p.kv_tile = p.q_tile + p.blocks;
    p.chunk = p.kv_tile + p.blocks;
    p.valid = reinterpret_cast<bool *>(p.chunk + 1);
    batch_schedule<<<(p.rows+127)/128, 128, 0, stream>>>(
        p.q_ptr, p.query_heads / p.kv_heads, p.rows, p.request, p.q_tile, p.kv_tile, p.valid, p.chunk);
    check(cudaGetLastError());
    if constexpr (Paged)
      check(d == 64 ? paged_prefill<64>(stream, p) : paged_prefill<128>(stream, p));
    else
      check(d == 64 ? ragged_prefill<64>(stream, p) : ragged_prefill<128>(stream, p));
  }
  static void launch(cudaStream_t stream, const Args &a, const Attrs &v, void *workspace, std::size_t) {
    auto *cursor = static_cast<int32_t *>(workspace);
    if (dtype(a) == DataType::kFloat16)
      return dispatch<half>(stream, a, v, cursor);
    dispatch<__nv_bfloat16>(stream, a, v, cursor);
  }
};
#ifdef INFINIOPS_FI_PAGED_PREFILL_ATTENTION_STATE
using PagedPrefillAttentionState = BatchPrefill<contracts::PagedPrefillAttentionState, true>;
#endif
#ifdef INFINIOPS_FI_RAGGED_PREFILL_ATTENTION_STATE
using RaggedPrefillAttentionState = BatchPrefill<contracts::RaggedPrefillAttentionState, false>;
#endif
#endif

#ifdef INFINIOPS_FI_PAGED_DECODE_ATTENTION_STATE
// Unsplit decoding needs just one tile per request. Fill the SDK scheduler
// metadata on the caller stream without a host synchronization or plan cache.
__global__ void single_tile_layout(int32_t *request, int32_t *tile, int32_t *chunk, uint32_t n) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    request[i] = i;
    tile[i] = 0;
    if (!i)
      *chunk = 0; // unused when partition_kv is false
  }
}

struct PagedDecodeAttentionState {
  using Op = contracts::PagedDecodeAttentionState;
  static constexpr bool pure = true;
  static DataType dtype(const Op::Args &a) { return a.query.dtype(); }
  static Support accepts(const Op::Args &a, const Op::Attrs &) {
    const auto d = a.query.size(2), h = a.key_cache.size(2);
    if ((d != 64 && d != 128) || h > 65535 || a.indices.size(0) > INT_MAX / a.key_cache.size(1))
      return Support::No("unsupported page width or grid size");
    return decode_group(a.query.size(1) / h);
  }
  static std::size_t workspace_bytes(const Op::Args &a) {
    return sizeof(int32_t) * (a.indices.numel() + a.indptr.numel() + 3*a.query.size(0) + 1);
  }
  template <class T>
  static void dispatch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &v, int32_t *cursor) {
    auto *indices = stage_indices(stream, cursor, a.indices);
    auto *offsets = stage_indices(stream, cursor, a.indptr);
    auto *last = stage_indices(stream, cursor, a.last_page_len);
    const uint32_t n = a.query.size(0), d = a.query.size(2);
    auto *request = cursor, *tile = request + n, *chunk = tile + n;
    single_tile_layout<<<(n+255)/256, 256, 0, stream>>>(request, tile, chunk, n);
    check(cudaGetLastError());
    PagedAttention<T> args{ptr<T>(a.query), ptr<T>(a.key_cache), ptr<T>(a.value_cache),
                           ptr<T>(a.out), ptr<float>(a.log2_lse), indices, offsets, last,
                           request, tile, chunk, n, uint32_t(a.key_cache.size(1)),
                           uint32_t(a.query.size(1)), uint32_t(a.key_cache.size(2)),
                           v.scale ? v.scale : 1.f / std::sqrt(float(d))};
    check(d == 64 ? paged_decode<64>(stream, args) : paged_decode<128>(stream, args));
  }
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &v, void *workspace,
                     std::size_t) {
    auto *cursor = static_cast<int32_t *>(workspace);
    if (dtype(a) == DataType::kFloat16)
      return dispatch<half>(stream, a, v, cursor);
    dispatch<__nv_bfloat16>(stream, a, v, cursor);
  }
};
#endif

#ifdef INFINIOPS_FI_SCALED_DOT_PRODUCT_ATTENTION_STATE
struct ScaledDotProductAttentionState {
  using Op = contracts::ScaledDotProductAttentionState;
  static constexpr bool pure = true;
  static DataType dtype(const Op::Args &a) { return a.query.dtype(); }
  static Support accepts(const Op::Args &a, const Op::Attrs &) {
    const auto d = a.query.size(2);
    if ((d != 64 && d != 128) || a.key.size(1) > 65535)
      return Support::No("unsupported dense attention width or KV grid");
    return a.query.size(0) == 1 ? decode_group(a.query.size(1) / a.key.size(1)) : Support::Yes();
  }

  template <unsigned D, class T>
  static void dispatch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &v) {
    DenseAttention<T> args{ptr<T>(a.query), ptr<T>(a.key), ptr<T>(a.value), ptr<T>(a.out),
                           ptr<float>(a.log2_lse), uint32_t(a.query.size(0)), uint32_t(a.key.size(0)),
                           uint32_t(a.query.size(1)), uint32_t(a.key.size(1)),
                           v.scale ? v.scale : 1.f / std::sqrt(float(D)), v.causal};
    check(args.query_len == 1 ? decode<D>(stream, args) : prefill<D>(stream, args));
  }

  template <class T>
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &v) {
    if constexpr (sizeof(T) == 2) {
      if (a.query.size(2) == 64)
        return dispatch<64, T>(stream, a, v);
      dispatch<128, T>(stream, a, v);
    } else {
      throw std::invalid_argument("invalid dense attention precision");
    }
  }
};
#endif
#ifdef INFINIOPS_FI_TOP_P_RENORM_PROBS
struct TopPRenormProbs {
  using Op = contracts::TopPRenormProbs;
  static constexpr bool pure = true;
  static DataType dtype(const Op::Args &a) { return a.input.dtype(); }
  static Support accepts(const Op::Args &, const Op::Attrs &) { return Support::Yes(); }
  template <class T>
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &v) {
    check(flashinfer::sampling::TopPRenormProb(ptr<float>(a.input), ptr<float>(a.out),
          nullptr, a.input.size(0), v.top_p, a.input.size(1), stream));
  }
};
#endif

#ifdef INFINIOPS_FI_TOP_K_RENORM_PROBS
struct TopKRenormProbs {
  using Op = contracts::TopKRenormProbs;
  using State = flashinfer::sampling::RadixRowState;
  static constexpr bool pure = true;
  static DataType dtype(const Op::Args &a) { return a.input.dtype(); }
  static Support accepts(const Op::Args &, const Op::Attrs &) { return Support::Yes(); }
  static std::size_t workspace_bytes(const Op::Args &a) {
    // The SDK launches at most one work group per row.
    return a.input.size(0) * sizeof(State);
  }
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &v,
                     void *workspace, std::size_t bytes) {
    check(cudaMemsetAsync(workspace, 0, bytes, stream));
    check(flashinfer::sampling::RadixTopKRenormProbMultiCTA<float, int32_t>(
        ptr<float>(a.input), ptr<float>(a.out), nullptr, a.input.size(0),
        v.top_k, a.input.size(1), static_cast<State *>(workspace), true, stream));
  }
};
#endif

#ifdef INFINIOPS_FI_ROTARY_EMBEDDING_FROM_POSITIONS
struct RotaryEmbeddingFromPositions {
  using Op = contracts::RotaryEmbeddingFromPositions;
  static constexpr bool pure = true;
  static DataType dtype(const Op::Args &a) { return a.query.dtype(); }
  static Support accepts(const Op::Args &a, const Op::Attrs &) {
    const auto d = a.query.size(2);
    if (d != 64 && d != 128 && d != 256 && d != 512)
      return Support::No("unsupported rotary head width");
    return Support::Yes();
  }
  template <class T>
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &v) {
    if constexpr (sizeof(T) == 2) {
      const auto d = a.query.size(2), q = a.query.size(1), k = a.key.size(1);
      check(flashinfer::BatchQKApplyRotaryPosIds(ptr<T>(a.query), ptr<T>(a.key), ptr<T>(a.out),
            ptr<T>(a.key_out), ptr<int32_t>(a.positions), a.query.size(0), q, k, d, d,
            q*d, d, k*d, d, q*d, d, k*d, d, v.interleave, v.scale, v.theta, stream));
    }
  }
};
#endif

struct PackBits final : sdk::Implementation<contracts::PackBits> {
  using Op = contracts::PackBits;
  static Support supports(const Context &ctx, const Op::Args &a, const Op::Attrs &) {
    int current = -1;
    if (ctx.device.type() != Device::Type::kNvidia || cudaGetDevice(&current) != cudaSuccess ||
        current != ctx.device.index())
      return Support::No("pack_bits requires its current NVIDIA device");
    if (a.input.numel() > INT_MAX)
      return Support::No("pack_bits requires int32 element indexing");
    return Support::Yes();
  }
  void execute(const Context &ctx, const Op::Args &a, const Op::Attrs &v) override {
    using namespace flashinfer::quantization;
    check(flashinfer::quantization::PackBits(ptr<bool>(a.input), ptr<uint8_t>(a.out),
          a.input.numel(), v.little_endian ? BitOrder::kLittle : BitOrder::kBig,
          static_cast<cudaStream_t>(ctx.stream)));
  }
};

template <bool Approx> __device__ __forceinline__ float gelu_gate(const float &x) {
  using namespace cutlass::epilogue::thread;
  if constexpr (Approx)
    return GELU_taylor<float>{}(x);
  return GELU<float>{}(x);
}

struct GeluAndMul {
  using Op = contracts::GeluAndMul;
  static constexpr bool pure = true;
  static DataType dtype(const Op::Args &a) { return a.input.dtype(); }
  static Support accepts(const Op::Args &a, const Op::Attrs &) {
    if (a.out.size(-1) % (16 / a.out.element_size()))
      return Support::No("packed GELU gate needs 16-byte rows");
    return Support::Yes();
  }

  template <class T, bool Approx>
  static void dispatch(cudaStream_t stream, const Op::Args &a) {
    constexpr unsigned lanes = 16 / sizeof(T);
    const unsigned width = a.out.size(-1), vectors = width / lanes;
    unsigned threads = std::min(256u, vectors);
    while (vectors % threads) --threads;
#ifdef INFINIOPS_FI_EXPLICIT_VECTOR_WIDTH
    flashinfer::activation::act_and_mul_kernel<T, gelu_gate<Approx>, lanes>
#else
    flashinfer::activation::act_and_mul_kernel<T, gelu_gate<Approx>>
#endif
        <<<static_cast<unsigned>(a.out.numel() / width), threads, 0, stream>>>(
            ptr<T>(a.out), ptr<T>(a.input), width);
    check(cudaGetLastError());
  }
  template <class T>
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &v) {
    if (v.approximate_tanh)
      return dispatch<T, true>(stream, a);
    dispatch<T, false>(stream, a);
  }
};

struct RmsNormOffset {
  using Op = contracts::RmsNormOffset;
  static constexpr bool pure = true;
  static DataType dtype(const Op::Args &a) { return a.input.dtype(); }
  static Support accepts(const Op::Args &, const Op::Attrs &) { return Support::Yes(); }

  template <class T>
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &v) {
    const uint32_t width = a.input.size(-1);
    check(flashinfer::norm::GemmaRMSNorm(ptr<T>(a.input), ptr<T>(a.weight), ptr<T>(a.out),
          a.input.numel() / width, width, width, width, v.eps, false, stream));
  }
};

template <class Contract> struct Merge {
  using Op = Contract;
  static constexpr bool pure = true;
  static DataType dtype(const typename Op::Args &a) { return a.out.dtype(); }
  static Support accepts(const typename Op::Args &a, const typename Op::Attrs &) {
    const auto d = a.out.size(-1);
    if (d != 64 && d != 128 && d != 256 && d != 512)
      return Support::No("unsupported attention state width");
    const auto lanes = std::max<std::size_t>(16 / a.out.element_size(), d / 32);
    if (a.out.size(1) > 1024 / (d / lanes))
      return Support::No("attention state exceeds launch width");
    return Support::Yes();
  }
};

struct MergeAttentionState : Merge<contracts::MergeAttentionState> {
  template <class T>
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &) {
    check(flashinfer::MergeState(ptr<T>(a.left), ptr<float>(a.left_lse),
          ptr<T>(a.right), ptr<float>(a.right_lse), ptr<T>(a.out), ptr<float>(a.lse),
          a.out.size(0), a.out.size(1), a.out.size(2), stream));
  }
};

struct MergeAttentionStates : Merge<contracts::MergeAttentionStates> {
  static Support accepts(const Op::Args &a, const Op::Attrs &v) {
    if (a.values.dtype() == DataType::kFloat32)
      return Support::No("FlashInfer multi-state merge requires FP16 or BF16 values");
    return Merge<Op>::accepts(a, v);
  }
  template <class T>
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &) {
    // The SDK instantiates 512-bit asynchronous loads for FP32, which
    // exceed the maximum 256 bits supported by its cascade primitive.
    if constexpr (sizeof(T) == 2)
      check(flashinfer::MergeStates(ptr<T>(a.values), ptr<float>(a.scores),
          ptr<T>(a.out), ptr<float>(a.lse), a.values.size(1), a.out.size(0),
          a.out.size(1), a.out.size(2), stream));
  }
};
} // namespace infini::ops::fi
