#ifndef INFINI_OPS_KUNLUN_FLASH_ATTN_WITH_KVCACHE_KERNEL_H_
#define INFINI_OPS_KUNLUN_FLASH_ATTN_WITH_KVCACHE_KERNEL_H_

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "base/flash_attn_with_kvcache.h"
#include "native/kunlun/elementwise_common.h"  // KunlunDtypeTag
#include "native/kunlun/launch2_declarations.h"

// Vendor `libxpu_flash_attention.so` (torch_xmlir package) implements paged
// decode attention over a block-tabled KV cache — the same cache contract
// InfiniOps uses (`[num_blocks, block_size, num_kv_heads, head_size]`, int32
// block table, per-sequence context lengths). The vendor header
// (`xhpc/xfa/include/flash_api.h`) declares the entry as
// `baidu::xpu::xfa::paged_attention_xft<T, TKVCACHE, TO, TL, TGEMM0, TGEMM1,
// TEW, TID, v_transed, quant_mode>`; `libxpu_flash_attention.so` ships the
// bf16/fp16 instantiations this wrapper binds. The context is the same
// `baidu::xpu::api::Context` family used by `libapiinfer.so`.
#include <xpu/refactor/context/newcontext.h>
#include <xpu/refactor/core/dtype.h>
#include <xpu/xdnn_types.h>

namespace baidu {
namespace xpu {
namespace xfa {

// The older non-xft paged entry (`flash_api.h` line ~298): context_len as a
// raw device pointer, no host-side VectorParam.
template <typename TQ, typename TKV, typename TO, typename TL, typename TGEMM0,
          typename TGEMM1, typename TEW, typename TID = int, int quant_mode = 0>
int paged_attention(
    api::Context* ctx, TO* out, const TQ* query, const TKV* key_cache,
    const TKV* value_cache, std::int64_t num_kv_heads, float scale,
    const TID* block_table, const TID* context_len, std::int64_t block_size,
    std::int64_t max_context_len, const float* alibi_slopes,
    std::int64_t batch_num, std::int64_t head_num, std::int64_t head_dim,
    std::int64_t max_num_blocks_per_seq, const float* query_maxptr = nullptr,
    const float* key_cache_maxptr = nullptr,
    const float* value_cache_maxptr = nullptr, float* out_maxptr = nullptr,
    const float* nonlinear_distances = nullptr, std::int64_t v_head_dim = -1);

// The xft entry (vllm's choice): context_len as VectorParam (cpu+xpu) and a
// valid_batch VectorParam; consumes the cache written by the vendor
//  (head-major per block).
template <typename T, typename TKVCACHE, typename TO, typename TL,
          typename TGEMM0, typename TGEMM1, typename TEW, typename TID,
          bool v_transed, int quant_mode>
int paged_attention_xft(
    api::Context* ctx, TO* out, const T* query, const T* key, const T* value,
    const TKVCACHE* key_cache, const TKVCACHE* value_cache,
    std::int64_t num_kv_heads, float scale, const TID* block_table,
    const api::VectorParam<TID>& context_len,
    const api::VectorParam<TID>& valid_batch, std::int64_t block_size,
    std::int64_t max_context_len, const float* alibi_slopes,
    std::int64_t batch_num, std::int64_t head_num, std::int64_t head_dim,
    std::int64_t max_num_blocks_per_seq = -1, const TO* shift = nullptr,
    const TO* smooth = nullptr, const float* query_maxptr = nullptr,
    const float* key_cache_maxptr = nullptr,
    const float* value_cache_maxptr = nullptr,
    const T* key_cache_scales = nullptr, const T* key_cache_zeros = nullptr,
    const T* value_cache_scales = nullptr, const T* value_cache_zeros = nullptr,
    float* out_maxptr = nullptr, std::int64_t v_head_dim = -1);

// Dispatch to a shipped instantiation: bf16 caches use float softmax/gemm
// accumulators; fp16 caches are all-fp16.
template <typename T>
struct VendorPagedAttn;

template <>
struct VendorPagedAttn<bfloat16> {
  static int call(api::Context* ctx, bfloat16* out, const bfloat16* query,
                  const bfloat16* key_cache, const bfloat16* value_cache,
                  std::int64_t num_kv_heads, float scale,
                  const int* block_table, const int* context_len,
                  std::int64_t block_size, std::int64_t max_context_len,
                  std::int64_t batch, std::int64_t head_num,
                  std::int64_t head_dim, std::int64_t max_blocks) {
    return paged_attention<bfloat16, bfloat16, bfloat16, float, float, float,
                           float, int, 0>(
        ctx, out, query, key_cache, value_cache, num_kv_heads, scale,
        block_table, context_len, block_size, max_context_len, nullptr, batch,
        head_num, head_dim, max_blocks);
  }
};

// Xft variant: consumes the raw cache (head-major layout written by the vendor
// reshape_and_cache) plus the real block table and context lens — no gather, no
// identity table, no transpose stage.
struct VendorPagedAttnXft {
  static int call_bf16(api::Context* ctx, bfloat16* out, const bfloat16* query,
                       const bfloat16* key_cache, const bfloat16* value_cache,
                       std::int64_t num_kv_heads, float scale,
                       const int* block_table, const int* context_len_dev,
                       const std::vector<int>& context_len_host,
                       std::int64_t block_size, std::int64_t max_context_len,
                       std::int64_t batch, std::int64_t head_num,
                       std::int64_t head_dim, std::int64_t max_blocks) {
    api::VectorParam<int> ctxlen{const_cast<int*>(context_len_host.data()),
                                 (int)context_len_host.size(),
                                 const_cast<int*>(context_len_dev)};
    api::VectorParam<int> valid_batch{nullptr, 0, nullptr};
    return paged_attention_xft<bfloat16, bfloat16, bfloat16, float, tfloat32,
                               tfloat32, float, int, false, 0>(
        ctx, out, query, /*key=*/nullptr, /*value=*/nullptr, key_cache,
        value_cache, num_kv_heads, scale, block_table, ctxlen, valid_batch,
        block_size, max_context_len, nullptr, batch, head_num, head_dim,
        max_blocks);
  }
};

template <>
struct VendorPagedAttn<float16> {
  static int call(api::Context* ctx, float16* out, const float16* query,
                  const float16* key_cache, const float16* value_cache,
                  std::int64_t num_kv_heads, float scale,
                  const int* block_table, const int* context_len,
                  std::int64_t block_size, std::int64_t max_context_len,
                  std::int64_t batch, std::int64_t head_num,
                  std::int64_t head_dim, std::int64_t max_blocks) {
    return paged_attention<float16, float16, float16, float16, float16, float16,
                           float16, int, 0>(
        ctx, out, query, key_cache, value_cache, num_kv_heads, scale,
        block_table, context_len, block_size, max_context_len, nullptr, batch,
        head_num, head_dim, max_blocks);
  }
};

template <typename T, typename TKVCACHE, typename TO, typename TL,
          typename TGEMM0, typename TGEMM1, typename TEW, typename TID,
          bool v_transed, int quant_mode>
int paged_attention_xft(
    baidu::xpu::api::Context* ctx, TO* out, const T* query, const T* key,
    const T* value, const TKVCACHE* key_cache, const TKVCACHE* value_cache,
    std::int64_t num_kv_heads, float scale, const TID* block_table,
    const baidu::xpu::api::VectorParam<TID>& context_len,
    const baidu::xpu::api::VectorParam<TID>& valid_batch,
    std::int64_t block_size, std::int64_t max_context_len,
    const float* alibi_slopes, std::int64_t batch_num, std::int64_t head_num,
    std::int64_t head_dim, std::int64_t max_num_blocks_per_seq, const TO* shift,
    const TO* smooth, const float* query_maxptr, const float* key_cache_maxptr,
    const float* value_cache_maxptr, const T* key_cache_scales,
    const T* key_cache_zeros, const T* value_cache_scales,
    const T* value_cache_zeros, float* out_maxptr, std::int64_t v_head_dim);

}  // namespace xfa
}  // namespace xpu
}  // namespace baidu

namespace infini::ops {

// The vendor ships `paged_attention_xft` instantiations pinned to specific
// accumulate types: `tfloat32` for bfloat16, `float16` (matching the data
// type) for float16. The trait maps our payload type onto the pairing the
// library actually exports.
// The vendor pins the accumulate types per data type: for bfloat16 the
// local accumulator TL is `float` with `tfloat32` GEMMs; for float16 all
// three are `float16` (TEW stays float in both).
template <typename T>
struct GemmAccum;
template <>
struct GemmAccum<bfloat16> {
  using type = tfloat32;
};
template <>
struct GemmAccum<float16> {
  using type = float16;
};

template <typename T>
struct LocalAccum;
template <>
struct LocalAccum<bfloat16> {
  using type = float;
};
template <>
struct LocalAccum<float16> {
  using type = float16;
};

template <>
class Operator<FlashAttnWithKvcache, Device::Type::kKunlun>
    : public FlashAttnWithKvcache {
 public:
  using FlashAttnWithKvcache::FlashAttnWithKvcache;

  static bool supports_impl(const Tensor q, Tensor k_cache, Tensor v_cache,
                            const std::optional<Tensor> k,
                            const std::optional<Tensor> v,
                            const std::optional<Tensor> rotary_cos,
                            const std::optional<Tensor> rotary_sin,
                            const std::optional<Tensor> cache_seqlens,
                            const std::optional<Tensor> cache_batch_idx,
                            const std::optional<Tensor> cache_leftpad,
                            const std::optional<Tensor> block_table,
                            const std::optional<Tensor> alibi_slopes,
                            const std::optional<double> softmax_scale,
                            const bool causal,
                            const std::vector<int64_t> window_size,
                            const double softcap, const bool rotary_interleaved,
                            const int64_t num_splits,
                            const bool return_softmax_lse, Tensor out,
                            std::optional<Tensor> softmax_lse) {
    // The vendor kernel takes none of the optional extensions below;
    // reject them at plan time instead of call time — the same
    // supports-precision the nvidia provider applies. `causal` is not
    // gated: the vendor kernel has no causal flag, and with one query
    // token per sequence (enforced below) attention over the cache is
    // causal regardless, so either flag computes the same result.
    if (k || v || rotary_cos || rotary_sin || cache_batch_idx ||
        cache_leftpad || alibi_slopes ||
        window_size != std::vector<int64_t>{-1, -1} || softcap != 0.0 ||
        num_splits != 0 || return_softmax_lse || softmax_lse ||
        !cache_seqlens) {
      return false;
    }
    if (!FlashAttnWithKvcache::supports(
            q, k_cache, v_cache, k, v, rotary_cos, rotary_sin, cache_seqlens,
            cache_batch_idx, cache_leftpad, block_table, alibi_slopes,
            softmax_scale, causal, window_size, softcap, rotary_interleaved,
            num_splits, return_softmax_lse, out, softmax_lse)) {
      return false;
    }
    // Paged decode only: the vendor kernel reads KV exclusively through
    // the block table and only supports its pinned page sizes; the static
    // backend's whole-slot pseudo pages (block_size == cache capacity,
    // e.g. 4096) keep their unfused path. The vendor kernel takes no
    // layout arguments, so the cache blocks must be fully dense
    // (the base only pins the last stride).
    const bool paged = block_table.has_value();
    const int64_t page_size = static_cast<int64_t>(k_cache.size(1));
    const bool cache_dense = k_cache.stride(2) == k_cache.size(3) &&
                             v_cache.stride(2) == v_cache.size(3);
    // The vendor kernel writes a dense [batch, 1, heads, dim] output; a
    // strided output view would be silently misplaced.
    // out may be an unsqueeze singleton view ([batch, 1, heads, dim] with
    // stride(1) == 0) — size(1)==1 makes the sequence stride irrelevant.
    const bool out_dense =
        (out.size(1) == 1 ||
         out.stride(1) == static_cast<int64_t>(out.size(2) * out.size(3))) &&
        out.stride(2) == static_cast<int64_t>(out.size(3));
    // The packed kernels address rows as dim/4 64-bit words: every row
    // base must be 8B aligned. Row offsets are multiples of dim (itself a
    // multiple of 4), so base-pointer alignment is sufficient — but an
    // element-offset view (e.g. a QKV split at an odd boundary) would
    // fault the device, so gate on the pointers explicitly.
    const auto word_aligned = [](const Tensor& t) {
      return (reinterpret_cast<uintptr_t>(t.data()) & 0x7) == 0;
    };
    // MLA-style v_head_dim != head_dim (e.g. 576/512) would silently
    // corrupt the packed kernels — they assume one shared dim.
    const bool ok =
        paged && cache_dense && out_dense && q.size(1) == 1 && page_size > 0 &&
        page_size <= 512 && k_cache.size(3) == q.size(3) &&
        v_cache.size(3) == q.size(3) &&
        // The packed decode kernels address rows as dim/4 64-bit words.
        q.size(3) % 4 == 0 && word_aligned(q) && word_aligned(k_cache) &&
        word_aligned(v_cache) && word_aligned(out) &&
        (q.dtype() == DataType::kBFloat16 || q.dtype() == DataType::kFloat16);
    return ok;
  }

  static bool supports(const Tensor q, Tensor k_cache, Tensor v_cache,
                       const std::optional<Tensor> k,
                       const std::optional<Tensor> v,
                       const std::optional<Tensor> rotary_cos,
                       const std::optional<Tensor> rotary_sin,
                       const std::optional<Tensor> cache_seqlens,
                       const std::optional<Tensor> cache_batch_idx,
                       const std::optional<Tensor> cache_leftpad,
                       const std::optional<Tensor> block_table,
                       const std::optional<Tensor> alibi_slopes,
                       const std::optional<double> softmax_scale,
                       const bool causal,
                       const std::vector<int64_t> window_size,
                       const double softcap, const bool rotary_interleaved,
                       const int64_t num_splits, const bool return_softmax_lse,
                       Tensor out, std::optional<Tensor> softmax_lse) {
    return supports_impl(q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
                         cache_seqlens, cache_batch_idx, cache_leftpad,
                         block_table, alibi_slopes, softmax_scale, causal,
                         window_size, softcap, rotary_interleaved, num_splits,
                         return_softmax_lse, out, softmax_lse);
  }

  static bool supports(const Tensor q, Tensor k_cache, Tensor v_cache,
                       const std::optional<Tensor> k,
                       const std::optional<Tensor> v,
                       const std::optional<Tensor> rotary_cos,
                       const std::optional<Tensor> rotary_sin,
                       const int64_t cache_seqlens,
                       const std::optional<Tensor> cache_batch_idx,
                       const std::optional<Tensor> cache_leftpad,
                       const std::optional<Tensor> block_table,
                       const std::optional<Tensor> alibi_slopes,
                       const std::optional<double> softmax_scale,
                       const bool causal,
                       const std::vector<int64_t> window_size,
                       const double softcap, const bool rotary_interleaved,
                       const int64_t num_splits, const bool return_softmax_lse,
                       Tensor out, std::optional<Tensor> softmax_lse) {
    return supports(q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
                    std::optional<Tensor>{}, cache_batch_idx, cache_leftpad,
                    block_table, alibi_slopes, softmax_scale, causal,
                    window_size, softcap, rotary_interleaved, num_splits,
                    return_softmax_lse, out, softmax_lse);
  }

  // The base declares one virtual overload taking a scalar
  // `cache_seqlens` and one taking an optional tensor; both must be
  // overridden, otherwise the class stays abstract and dispatch silently
  // skips it. The scalar form forwards to the tensor form.
  void operator()(const Tensor q, Tensor k_cache, Tensor v_cache,
                  const std::optional<Tensor> k, const std::optional<Tensor> v,
                  const std::optional<Tensor> rotary_cos,
                  const std::optional<Tensor> rotary_sin,
                  const int64_t cache_seqlens,
                  const std::optional<Tensor> cache_batch_idx,
                  const std::optional<Tensor> cache_leftpad,
                  const std::optional<Tensor> block_table,
                  const std::optional<Tensor> alibi_slopes,
                  const std::optional<double> softmax_scale, const bool causal,
                  const std::vector<int64_t> window_size, const double softcap,
                  const bool rotary_interleaved, const int64_t num_splits,
                  const bool return_softmax_lse, Tensor out,
                  std::optional<Tensor> softmax_lse) const override {
    // The base class requires this scalar overload to exist, but this
    // backend only computes from a per-sequence lengths tensor (a scalar
    // length cannot express a batch). Forwarding an empty tensor would
    // silently drop the caller's value, so fail loudly instead.
    (void)cache_seqlens;
    throw std::invalid_argument(
        "kunlun flash_attn_with_kvcache requires tensor cache_seqlens; the "
        "scalar overload is not supported");
  }

  void operator()(const Tensor q, Tensor k_cache, Tensor v_cache,
                  const std::optional<Tensor> k, const std::optional<Tensor> v,
                  const std::optional<Tensor> rotary_cos,
                  const std::optional<Tensor> rotary_sin,
                  const std::optional<Tensor> cache_seqlens,
                  const std::optional<Tensor> cache_batch_idx,
                  const std::optional<Tensor> cache_leftpad,
                  const std::optional<Tensor> block_table,
                  const std::optional<Tensor> alibi_slopes,
                  const std::optional<double> softmax_scale, const bool causal,
                  const std::vector<int64_t> window_size, const double softcap,
                  const bool rotary_interleaved, const int64_t num_splits,
                  const bool return_softmax_lse, Tensor out,
                  std::optional<Tensor> softmax_lse) const override {
    Validate(k, v, rotary_cos, rotary_sin, cache_batch_idx, cache_leftpad,
             alibi_slopes, window_size, softcap, num_splits, return_softmax_lse,
             softmax_lse);

    // [batch, 1, heads, dim] vendor BLHD decode layout.
    const int64_t batch = q.size(0);
    const int64_t head_num = q.size(2);
    const int64_t head_dim = q.size(3);
    const int64_t kv_head_num = k_cache.size(2);
    const int64_t block_size = k_cache.size(1);
    const float scale = static_cast<float>(
        softmax_scale.value_or(1.0 / std::sqrt(static_cast<double>(head_dim))));

    // Reserved for vendor entry points that inherit their stream from the
    // context; the calls below create dedicated contexts bound to the
    // caller's InfiniRT stream instead.
    baidu::xpu::api::Context* ctx = VendorContext();
    (void)ctx;
    // Null `valid_batch` means one query per batch entry (one-to-one
    // mapping); InfiniLM decode steps submit exactly that, so the kernel
    // gets an empty vector there.

    int rc;
    const int dtype_tag = detail::KunlunDtypeTag(q.dtype());
    if (q.dtype() == DataType::kBFloat16) {
      rc = Run<bfloat16>(ctx, stream_, q, k_cache, v_cache, cache_seqlens,
                         block_table, out, batch, head_num, kv_head_num,
                         head_dim, block_size, scale, dtype_tag);
    } else {
      rc = Run<float16>(ctx, stream_, q, k_cache, v_cache, cache_seqlens,
                        block_table, out, batch, head_num, kv_head_num,
                        head_dim, block_size, scale, dtype_tag);
    }
    if (rc != 0) {
      throw std::runtime_error("kunlun paged_attention_xft failed, rc=" +
                               std::to_string(rc));
    }
  }

 private:
  template <typename T>
  static int Run(baidu::xpu::api::Context* ctx, void* stream, const Tensor& q,
                 const Tensor& k_cache, const Tensor& v_cache,
                 const std::optional<Tensor>& cache_seqlens,
                 const std::optional<Tensor>& block_table, const Tensor& out,
                 int64_t batch, int64_t head_num, int64_t kv_head_num,
                 int64_t head_dim, int64_t block_size, float scale,
                 int dtype_tag) {
    // The vendor kernel reads a dense [batch, 1, heads, dim] query. The
    // caller may pass a split view of the fused-QKV output whose sequence
    // stride spans Q+K+V, so compact non-dense inputs first.
    const T* query = static_cast<const T*>(q.data());
    if (q.stride(1) != q.size(2) * q.size(3) ||
        q.stride(2) != static_cast<int64_t>(q.size(3)) || q.stride(3) != 1) {
      const int64_t batch = q.size(0);
      const int64_t heads = q.size(2);
      const int64_t dim = q.size(3);
      // The row copy below assumes a unit inner stride; the base contract
      // (`q.stride(-1) == 1`) guarantees it, but fail loudly if a direct
      // caller ever violates it.
      if (q.stride(3) != 1) {
        return -1005;
      }
      // Device-side strided compaction (LaunchCopy takes HOST metadata
      // and uploads it inside MakeMeta — no stream-ordered hazard, unlike
      // the 28 blocking D2H xpu_memcpy calls this replaces).
      thread_local T* q_dense_dev = nullptr;
      thread_local int64_t q_dense_cap = 0;
      const int64_t q_elems = batch * heads * dim;
      if (q_dense_cap < q_elems) {
        // xpu_free reclaims without fencing (measured on the
        // P800); drain the stream before the scratch goes back.
        if (q_dense_dev) xpu_wait(static_cast<XPUStream>(stream));
        if (q_dense_dev) xpu_free(q_dense_dev);
        q_dense_dev = nullptr;
        q_dense_cap = 0;
        void* raw = nullptr;
        if (xpu_malloc(&raw, q_elems * sizeof(T)) != 0) {
          return -1002;
        }
        q_dense_dev = static_cast<T*>(raw);
        q_dense_cap = q_elems;
      }
      {
        // Treat q as [batch, heads, dim] with per-axis strides.
        const long long qc_shape[3] = {batch, heads, dim};
        const long long qc_in[3] = {(long long)q.stride(0),
                                    (long long)q.stride(2), 1};
        const long long qc_out[3] = {heads * dim, dim, 1};
        kunlun_launch::LaunchCopy(sizeof(T), q_dense_dev, q.data(), 3, qc_shape,
                                  qc_in, qc_out, (unsigned long long)q_elems,
                                  stream);
      }
      query = q_dense_dev;
    }
    // The vendor decode kernel addresses the cache as
    // `[num_blocks, num_kv_heads, page_size, head_dim]` (head-major — the
    // view vLLM-XPU's own paged_attn.py takes), while the InfiniOps/FA
    // contract is `[num_blocks, page_size, num_kv_heads, head_dim]`
    // (token-major, what reshape_and_cache_flash writes and the unit
    // tests verify). MQA (kv_head_num == 1) makes the two layouts
    // coincide; GQA needs the in-block axes swapped, so transpose each
    // cache into a scratch half first (one device pass per cache per
    // decode step; unwritten pages hold garbage in either layout and are
    // never read because context_len bounds the window).
    // Per-sequence context lengths: the vendor reads `VectorParam.cpu` on
    // the host for launch planning and `VectorParam.xpu` on-card, so
    // materialize the host copy via the vendor runtime's device-to-host
    // helper.
    thread_local std::vector<int> context_len_host;
    const int* context_len_dev =
        cache_seqlens ? static_cast<const int*>(cache_seqlens->data())
                      : nullptr;
    const int64_t context_len_count =
        cache_seqlens ? static_cast<int64_t>(cache_seqlens->size(0)) : batch;
    // Per-sequence context lengths are re-read on EVERY call. The engine
    // rewrites cache_seqlens once per decode step through its own submission
    // path, and the pool allocator may hand the rewritten tensor the same
    // device address every step — a pointer/count cache would then serve a
    // stale window (decode attends over fixed lengths, output repeats one
    // token). The D2H is 4 bytes behind a full-device wait: ~0.02 ms per
    // call, ~0.5 ms per 28-layer step, noise next to the decode ITL.
    if (context_len_dev) {
      context_len_host.assign(context_len_count, 0);
      // The engine writes cache_seqlens via its own submission path; only a
      // full-device wait guarantees the H2D landed before this D2H read
      // (stream-scoped waits have raced it — read stale lengths, decode
      // attends over a fixed window, output repeats one token).
      xpu_wait(nullptr);
      if (xpu_memcpy(context_len_host.data(), context_len_dev,
                     context_len_host.size() * sizeof(int),
                     XPU_DEVICE_TO_HOST) != 0) {
        return -1000;
      }
    }
    const int64_t max_context_len =
        block_table ? block_table->size(1) * block_size : k_cache.size(1);
    const int64_t max_blocks_per_seq = block_table ? block_table->size(1) : 1;
    int* context_len_host_ptr =
        context_len_dev ? context_len_host.data() : nullptr;
    auto* o = static_cast<T*>(const_cast<void*>(out.data()));
    const int* block_table_ptr =
        block_table ? static_cast<const int*>(block_table->data()) : nullptr;
    const int num_blocks_kv = static_cast<int>(k_cache.size(0));
    const auto* key_cache = static_cast<const T*>(k_cache.data());
    const auto* value_cache = static_cast<const T*>(v_cache.data());
    // Decode fast path: the vendor xft entry consumes the RAW head-major
    // cache (written by vendor reshape_and_cache) with the real block
    // table — no gather, no identity table, no transpose stage. Verified
    // end-to-end; falls back to the decomposed chain on failure.
    {
      // Host-side context lens are cached from the D2H above. The vendor
      // kernel derives its scheduling window from max_context_len, so it
      // must cover the LONGEST sequence — taking batch 0's length truncates
      // attention for every other row once sequences diverge.
      bool lens_ok = true;
      int clen0 = (int)max_context_len;
      if (context_len_host_ptr != nullptr && batch > 0) {
        clen0 = context_len_host_ptr[0];
        for (int64_t b = 1; b < batch; ++b) {
          clen0 = std::max(clen0, context_len_host_ptr[b]);
        }
      } else if (context_len_dev != nullptr) {
        lens_ok = false;  // no host copy available
      }
      // The raw-cache handoff assumes the head-major physical layout that
      // KL_CACHE_HEAD_MAJOR_DEVICE == 1 builds write (vendor
      // reshape_and_cache); a token-major build would be silently
      // misread here. The macro is a compile-time constant, so this
      // folds away on the default (head-major) build.
      if (KL_CACHE_HEAD_MAJOR_DEVICE != 0 && lens_ok &&
          block_table_ptr != nullptr && clen0 > 0) {
        const int64_t page_words = block_size * head_num * head_dim;
        const int64_t pages = (clen0 + block_size - 1) / block_size;
        // Pure-vendor decode: hand the RAW cache (head-major, written by the
        // vendor reshape_and_cache) straight to the vendor xft entry — no
        // gather, no identity table, no transpose stage, no scratch.
        thread_local baidu::xpu::api::Context* vctx = nullptr;
        if (vctx == nullptr) {
          vctx = baidu::xpu::api::create_context();
        }
        vctx->set_stream(static_cast<XPUStream>(stream));
        int rc;
        if constexpr (std::is_same<T, bfloat16>::value) {
          rc = baidu::xpu::xfa::VendorPagedAttnXft::call_bf16(
              vctx, static_cast<bfloat16*>(o),
              static_cast<const bfloat16*>(query),
              static_cast<const bfloat16*>(key_cache),
              static_cast<const bfloat16*>(value_cache),
              (std::int64_t)kv_head_num, scale, block_table_ptr,
              context_len_dev, context_len_host, (std::int64_t)block_size,
              (std::int64_t)(pages * block_size), (std::int64_t)batch,
              (std::int64_t)head_num, (std::int64_t)head_dim,
              (std::int64_t)max_blocks_per_seq);
        } else {
          rc = -1006;  // fp16 xft pairing pending; falls back to decomposed
                       // chain.
        }
        if (rc == 0) {
          return 0;
        }
        // rc != 0: fall through to the decomposed chain.
      }
    }
    // Fallback decomposed chain: `paged_attention_xft` mis-resolves GQA at
    // context_len > 1 and the raw-cache `paged_attention` variant hangs —
    // the chain below is verified against a torch reference.
    // Decomposed decode path: the vendor paged kernel both mis-resolves GQA
    // (all q heads read one kv group at ctx>1) and stalls at the broadcast
    // kv_head_num == head_num shape, so gather the pages, broadcast kv heads
    // to q heads, and run QK -> softmax -> Pv with our own kernels — the
    // chain verified against a torch reference in the C++ probes.
    // Scratch sizing: the longest ACTUAL context (host lens were D2H'd
    // above) bounds every row the gather/score stages touch. Sizing by
    // the cache CAPACITY would reserve for pages that are never read
    // (batch 8 x 32k capacity x 28 heads x 128 dim is ~7.5 GB per
    // thread). Fall back to capacity when no host lens are available.
    int clen_eff = 0;
    if (context_len_host_ptr != nullptr) {
      for (int64_t b = 0; b < batch; ++b) {
        clen_eff = std::max(clen_eff, context_len_host_ptr[b]);
      }
    }
    if (clen_eff <= 0 || clen_eff > (int)max_context_len) {
      clen_eff = static_cast<int>(max_context_len);
    }
    const int clen_max = clen_eff;
    const int64_t kv_gather_elems =
        (int64_t)batch * clen_max * head_num * head_dim;
    // Scratch layout: k_tmp + v_tmp + k_ext + v_ext (T each) + scores (f32).
    // The capacity key must cover the WHOLE allocation — tracking only the
    // kv-gather part lets a shape change (smaller head_dim, more heads)
    // reuse a buffer whose scores tail is smaller than the new batch *
    // head_num * clen_max, and the score writes then overrun the heap.
    const size_t dec_bytes = (size_t)kv_gather_elems * 4 * 2 +
                             (size_t)batch * head_num * clen_max * 4;
    thread_local void* dec_scratch = nullptr;
    thread_local size_t dec_cap = 0;
    if (dec_cap < dec_bytes) {
      // xpu_free reclaims without fencing (measured on the
      // P800); drain the stream before the scratch goes back.
      if (dec_scratch) xpu_wait(static_cast<XPUStream>(stream));
      if (dec_scratch) xpu_free(dec_scratch);
      dec_scratch = nullptr;
      dec_cap = 0;
      void* raw = nullptr;
      if (xpu_malloc(&raw, dec_bytes) != 0) {
        return -1002;
      }
      dec_scratch = raw;
      dec_cap = dec_bytes;
    }
    // Gather lands in a kv-sized staging half; the GQA broadcast writes
    // the q-head-expanded half. In-place broadcast would overwrite unread
    // source rows (out grows kv->q heads inside the same buffer).
    auto* k_tmp = static_cast<T*>(dec_scratch);
    auto* v_tmp = k_tmp + kv_gather_elems;
    auto* k_ext = v_tmp + kv_gather_elems;
    auto* v_ext = k_ext + kv_gather_elems;
    float* scores = reinterpret_cast<float*>(v_ext + kv_gather_elems);
    // A static cache arrives without a block table; GatherPageKernel
    // dereferences the table unconditionally, so serve it an identity
    // table instead of nullptr. The static cache layout is
    // [batch, CT, kvh, dim] — one page run per batch — so batch b's
    // pages start at b * (CT / block_size); build one table covering
    // every batch (batch * ceil(CT / block_size) entries).
    thread_local int* ident = nullptr;
    thread_local int64_t ident_cap = 0;
    int64_t pages_per_batch = 0;
    if (block_table_ptr == nullptr) {
      pages_per_batch =
          ((int64_t)max_context_len + block_size - 1) / block_size;
      const int64_t ident_pages = batch * pages_per_batch;
      if (ident_cap < ident_pages) {
        // xpu_free reclaims without fencing (measured on the
        // P800); drain the stream before the scratch goes back.
        if (ident) xpu_wait(static_cast<XPUStream>(stream));
        if (ident) xpu_free(ident);
        ident = nullptr;
        ident_cap = 0;
        void* raw = nullptr;
        if (xpu_malloc(&raw, (size_t)ident_pages * sizeof(int)) != 0) {
          return -1002;
        }
        ident = static_cast<int*>(raw);
        ident_cap = ident_pages;
        std::vector<int> ident_h((size_t)ident_pages);
        for (int64_t i = 0; i < ident_pages; ++i) {
          ident_h[(size_t)i] = (int)i;
        }
        if (xpu_memcpy(ident, ident_h.data(), (size_t)ident_pages * sizeof(int),
                       XPU_HOST_TO_DEVICE) != 0) {
          return -1000;
        }
      }
    }
    for (int64_t b = 0; b < batch; ++b) {
      const int clen =
          context_len_host_ptr ? context_len_host_ptr[b] : (int)max_context_len;
      // Metadata sanity gate: a context length beyond the table's addressable
      // window means the D2H raced the engine's H2D (garbage) — fail loudly
      // instead of gathering over unmapped memory.
      if (clen < 0 || clen > (int)max_context_len) {
        return -1004;
      }

      const int* bt_row = block_table_ptr != nullptr
                              ? block_table_ptr + b * max_blocks_per_seq
                              : ident + b * pages_per_batch;
      T* k_b = k_ext + b * clen_max * head_num * head_dim;
      T* v_b = v_ext + b * clen_max * head_num * head_dim;
      T* o_b = o + b * head_num * head_dim;
      kunlun_launch::LaunchGatherPage(k_tmp, key_cache, bt_row,
                                      (int)max_blocks_per_seq, (int)block_size,
                                      (int)kv_head_num, (int)head_dim, clen,
                                      num_blocks_kv, dtype_tag, stream);
      kunlun_launch::LaunchGatherPage(v_tmp, value_cache, bt_row,
                                      (int)max_blocks_per_seq, (int)block_size,
                                      (int)kv_head_num, (int)head_dim, clen,
                                      num_blocks_kv, dtype_tag, stream);
      kunlun_launch::LaunchGqaBroadcast(k_b, k_tmp, clen, (int)kv_head_num,
                                        (int)head_num, (int)head_dim, stream);
      kunlun_launch::LaunchGqaBroadcast(v_b, v_tmp, clen, (int)kv_head_num,
                                        (int)head_num, (int)head_dim, stream);

      // q_b: this batch's query slice — the kernel indexes [heads] within
      // one sequence, so the batch stride must be applied here (k_b/o_b/
      // scores are already per-batch).
      const T* q_b = query + b * head_num * head_dim;
      kunlun_launch::LaunchQK(scores + b * head_num * clen_max, q_b, k_b, scale,
                              clen, (int)head_num, (int)head_dim, dtype_tag,
                              stream);
      kunlun_launch::LaunchPv(o_b, scores + b * head_num * clen_max, v_b, clen,
                              (int)head_num, (int)head_dim, dtype_tag, stream);
    }
    xpu_wait(static_cast<XPUStream>(stream));
    return 0;
  }

  static void Validate(const std::optional<Tensor>& k,
                       const std::optional<Tensor>& v,
                       const std::optional<Tensor>& rotary_cos,
                       const std::optional<Tensor>& rotary_sin,
                       const std::optional<Tensor>& cache_batch_idx,
                       const std::optional<Tensor>& cache_leftpad,
                       const std::optional<Tensor>& alibi_slopes,
                       const std::vector<int64_t>& window_size, double softcap,
                       int64_t num_splits, bool return_softmax_lse,
                       const std::optional<Tensor>& softmax_lse) {
    if (k.has_value() || v.has_value() || rotary_cos.has_value() ||
        rotary_sin.has_value() || cache_batch_idx.has_value() ||
        cache_leftpad.has_value() || alibi_slopes.has_value() ||
        window_size != std::vector<int64_t>{-1, -1} || softcap != 0.0 ||
        num_splits != 0 || return_softmax_lse || softmax_lse.has_value()) {
      throw std::invalid_argument(
          "kunlun FlashAttnWithKvcache received an unsupported option");
    }
  }

  static baidu::xpu::api::Context* VendorContext() {
    thread_local baidu::xpu::api::Context* ctx = nullptr;
    if (ctx == nullptr) {
      ctx = baidu::xpu::api::create_context();
      // Reserved for vendor entry points that inherit their stream from the
      // context (left null = device default stream). The decode path does
      // NOT go through this context: Run() creates a dedicated context per
      // vendor call and binds it to the caller's InfiniRT stream so the
      // gather kernels and the vendor kernel order against InfiniRT.
      ctx->set_stream(nullptr);
    }
    return ctx;
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_KUNLUN_FLASH_ATTN_WITH_KVCACHE_KERNEL_H_
