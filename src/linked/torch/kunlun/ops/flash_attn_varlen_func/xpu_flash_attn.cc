#include "linked/torch/kunlun/ops/flash_attn_varlen_func/xpu_flash_attn.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "linked/torch/kunlun/cache_layout.h"
#include "native/kunlun/elementwise_common.h"
#include "native/kunlun/launch2_declarations.h"
#include "native/kunlun/scratch_cache.h"

// Vendor `libxpu_flash_attention.so` (xmlir package) provides varlen prefill
// attention. `qlod`/`kvlod` carry both host (launch planning) and device
// copies, matching how vLLM-XPU invokes the dense path. The vendor header
// lives at torch_xmlir/xhpc/xfa/include/flash_api.h (not on the CMake include
// path), so the declaration below mirrors it; enum values match
// xpu/internal/attention/attention_types.h.
#include <xpu/refactor/context/newcontext.h>
#include <xpu/refactor/core/dtype.h>
#include <xpu/xdnn_types.h>

namespace baidu::xpu::xfa {

template <typename T_Q, typename T_KV, typename T_KV_C, typename T_BIAS,
          typename T_O, typename T_GEMM0, typename T_GEMM1, typename T_EW,
          typename TID, int64_t quant_mode>
int flash_attention_context_vllm(
    baidu::xpu::api::Context* ctx, const T_Q* q, const T_KV* k, const T_KV* v,
    const T_BIAS* mask_bias, T_O* o, std::int64_t batch_num,
    std::int64_t max_seq_q, std::int64_t max_seq_kv, std::int64_t head_num,
    std::int64_t head_dim, std::int64_t kv_head_num, const float* alibi_slopes,
    const baidu::xpu::api::VectorParam<TID>& qlod,
    const baidu::xpu::api::VectorParam<TID>& kvlod,
    const std::vector<std::int64_t>& mask_bias_shape,
    const std::vector<std::int64_t>& alibi_slopes_shape,
    const bool is_causal_mask, const bool is_qkv_fusion,
    std::int64_t qkv_layout, std::int64_t vsl_type, const float* q_maxptr,
    const float* k_maxptr, const float* v_maxptr, float* o_maxptr,
    std::int64_t vo_head_dim, const T_KV_C* k_cache, const T_KV_C* v_cache,
    const float* k_cache_maxptr, const float* v_cache_maxptr,
    std::int64_t block_size, std::int64_t max_blocks_per_seq,
    std::int64_t prefill_len, const TID* block_tables, float alpha,
    std::int64_t swa_left_size, std::int64_t swa_right_size, T_EW* softmax_lse,
    bool unpadded_lse, const float* attn_sink, const TID* q_pos);

}  // namespace baidu::xpu::xfa

namespace infini::ops {

// The vendor instantiates flash_attention_context_vllm with fixed accumulate
// types per payload dtype: float GEMMs for bfloat16 and float16 GEMMs for
// float16.
template <typename T>
struct CtxVllmGemm;
template <>
struct CtxVllmGemm<bfloat16> {
  using type = float;
};
template <>
struct CtxVllmGemm<float16> {
  using type = float16;
};

template <typename T>
struct CtxVllmBias;
template <>
struct CtxVllmBias<bfloat16> {
  using type = float;
};
template <>
struct CtxVllmBias<float16> {
  using type = float16;
};

namespace {

// AttnQKVLayout_t::ATTN_BLHD and AttnMatrixVslType_t::ATTN_LVSL from the
// vendor attention_types.h: packed BLHD tensors with prefix-sum qlod/kvlod.
// The linked required_symbols contract checks the function signature only,
// not these enum values; recheck both constants when bumping the exact
// xmlir version pin in src/linked/torch/kunlun/xpu_flash_attention.yaml.
constexpr std::int64_t kAttnQkvLayoutBlhd = 0x10;
constexpr std::int64_t kAttnMatrixVslLvsl = 0x10;

baidu::xpu::api::Context* VarlenVendorContext() {
  thread_local baidu::xpu::api::Context* ctx = nullptr;
  if (ctx == nullptr) {
    ctx = baidu::xpu::api::create_context();
  }
  return ctx;
}

template <typename T>
int VarlenRun(void* stream, const Tensor& q, const Tensor& k, const Tensor& v,
              const Tensor& cu_seqlens_q, const Tensor& cu_seqlens_k,
              const Tensor& block_table, const Tensor& out, int64_t batch,
              int64_t max_seq_q, int64_t max_seq_kv, int64_t head_num,
              int64_t kv_head_num, int64_t head_dim, float alpha, bool causal) {
  // The vendor dense path consumes packed [tokens, heads, dim] K/V. Gather
  // the paged head-major cache into a dense scratch first.
  const int page_size = static_cast<int>(k.size(1));
  const int block_table_stride = static_cast<int>(block_table.size(1));

  thread_local std::vector<int> kvlod_host;
  kvlod_host.assign(cu_seqlens_k.numel(), 0);
  xpu_wait(nullptr);
  if (xpu_memcpy(kvlod_host.data(), cu_seqlens_k.data(),
                 kvlod_host.size() * sizeof(int), XPU_DEVICE_TO_HOST) != 0) {
    return -1000;
  }
  for (size_t i = 0; i < kvlod_host.size(); ++i) {
    const int value = kvlod_host[i];
    if (value < 0 || (i > 0 && value < kvlod_host[i - 1]) ||
        value > (1 << 24)) {
      return -1003;
    }
  }
  const int64_t kv_tokens = kvlod_host.back();

  const int64_t kv_elems = kv_tokens * kv_head_num * head_dim;
  void* kv_scratch = kunlun_scratch::Acquire(
      stream, static_cast<size_t>(kv_elems) * sizeof(T) * 2, "var_kv");
  if (kv_scratch == nullptr) {
    return -1002;
  }
  T* k_dense = static_cast<T*>(kv_scratch);
  T* v_dense = k_dense + kv_elems;
  const int tag = detail::KunlunDtypeTag(q.dtype());

  const int num_blocks = static_cast<int>(k.size(0));
  kunlun_launch::LaunchGatherKv(
      tag, k_dense, k.data(), cu_seqlens_k.data(), block_table.data(),
      static_cast<int>(kv_head_num), static_cast<int>(head_dim), page_size,
      block_table_stride, static_cast<int>(batch), static_cast<int>(kv_tokens),
      num_blocks, stream);
  kunlun_launch::LaunchGatherKv(
      tag, v_dense, v.data(), cu_seqlens_k.data(), block_table.data(),
      static_cast<int>(kv_head_num), static_cast<int>(head_dim), page_size,
      block_table_stride, static_cast<int>(batch), static_cast<int>(kv_tokens),
      num_blocks, stream);
  xpu_wait(static_cast<XPUStream>(stream));

  // The vendor kernel requires dense Q; compact split fused-QKV views.
  const T* q_ptr = static_cast<const T*>(q.data());
  if (!kunlun_layout::DenseRows3D(q)) {
    const int64_t tokens = q.size(0);
    const int64_t heads = q.size(1);
    const int64_t dim = q.size(2);
    const int64_t q_elems = tokens * heads * dim;
    void* q_scratch =
        kunlun_scratch::Acquire(stream, q_elems * sizeof(T), "var_q");
    if (q_scratch == nullptr) {
      return -1002;
    }
    const long long shape[3] = {tokens, heads, dim};
    const long long in_strides[3] = {static_cast<long long>(q.stride(0)),
                                     static_cast<long long>(q.stride(1)),
                                     static_cast<long long>(q.stride(2))};
    const long long out_strides[3] = {heads * dim, dim, 1};
    kunlun_launch::LaunchCopy(sizeof(T), q_scratch, q.data(), 3, shape,
                              in_strides, out_strides, q_elems, stream);
    xpu_wait(static_cast<XPUStream>(stream));
    q_ptr = static_cast<const T*>(q_scratch);
  }

  const T* k_ptr = k_dense;
  const T* v_ptr = v_dense;
  int64_t vendor_kv_heads = kv_head_num;
  if (head_num != kv_head_num) {
    const int64_t ext_elems = kv_tokens * head_num * head_dim;
    void* ext_scratch = kunlun_scratch::Acquire(
        stream, static_cast<size_t>(ext_elems) * sizeof(T) * 2, "var_ext");
    if (ext_scratch == nullptr) {
      return -1002;
    }
    T* k_ext = static_cast<T*>(ext_scratch);
    T* v_ext = k_ext + ext_elems;
    kunlun_launch::LaunchGqaBroadcast(
        k_ext, k_dense, static_cast<int>(kv_tokens),
        static_cast<int>(kv_head_num), static_cast<int>(head_num),
        static_cast<int>(head_dim), stream);
    kunlun_launch::LaunchGqaBroadcast(
        v_ext, v_dense, static_cast<int>(kv_tokens),
        static_cast<int>(kv_head_num), static_cast<int>(head_num),
        static_cast<int>(head_dim), stream);
    xpu_wait(static_cast<XPUStream>(stream));
    k_ptr = k_ext;
    v_ptr = v_ext;
    vendor_kv_heads = head_num;
  }

  baidu::xpu::api::Context* ctx = VarlenVendorContext();
  ctx->set_stream(stream);
  const int* qlod_dev = static_cast<const int*>(cu_seqlens_q.data());
  const int* kvlod_dev = static_cast<const int*>(cu_seqlens_k.data());
  thread_local std::vector<int> qlod_host;
  qlod_host.assign(cu_seqlens_q.numel(), 0);
  if (xpu_memcpy(qlod_host.data(), qlod_dev, qlod_host.size() * sizeof(int),
                 XPU_DEVICE_TO_HOST) != 0) {
    return -1000;
  }
  baidu::xpu::api::VectorParam<int> qlod{qlod_host.data(),
                                         static_cast<int>(cu_seqlens_q.numel()),
                                         const_cast<int*>(qlod_dev)};
  baidu::xpu::api::VectorParam<int> kvlod{
      kvlod_host.data(), static_cast<int>(cu_seqlens_k.numel()),
      const_cast<int*>(kvlod_dev)};

  // ATTN_LVSL consumes the dense q/k/v pointers with prefix-sum qlod/kvlod.
  // The old native kernel's LVSL/GQA warning applied to the vendor paged path
  // (cache pointers + block tables), not this dense gathered path; using
  // ATTN_NOVSL here produced wrong output when batch q/k lengths differed (and
  // ATTN_LVSL is verified by the variable-length GQA tests, including 32/2).
  return baidu::xpu::xfa::flash_attention_context_vllm<
      T, T, T, typename CtxVllmBias<T>::type, T, typename CtxVllmGemm<T>::type,
      typename CtxVllmGemm<T>::type, float, int, /*quant_mode=*/0>(
      ctx, q_ptr, k_ptr, v_ptr, /*mask_bias=*/nullptr,
      static_cast<T*>(const_cast<void*>(out.data())),
      static_cast<std::int64_t>(batch), max_seq_q, max_seq_kv,
      static_cast<std::int64_t>(head_num), static_cast<std::int64_t>(head_dim),
      static_cast<std::int64_t>(vendor_kv_heads), /*alibi_slopes=*/nullptr,
      qlod, kvlod, /*mask_bias_shape=*/{}, /*alibi_slopes_shape=*/{}, causal,
      /*is_qkv_fusion=*/false, /*qkv_layout=*/kAttnQkvLayoutBlhd,
      /*vsl_type=*/kAttnMatrixVslLvsl, /*q_maxptr=*/nullptr,
      /*k_maxptr=*/nullptr, /*v_maxptr=*/nullptr, /*o_maxptr=*/nullptr,
      /*vo_head_dim=*/-1, /*k_cache=*/nullptr, /*v_cache=*/nullptr,
      /*k_cache_maxptr=*/nullptr, /*v_cache_maxptr=*/nullptr,
      /*block_size=*/-1, /*max_blocks_per_seq=*/-1, /*prefill_len=*/-1,
      /*block_tables=*/nullptr, alpha, /*swa_left_size=*/-1,
      /*swa_right_size=*/-1, /*softmax_lse=*/nullptr, /*unpadded_lse=*/false,
      /*attn_sink=*/nullptr, /*q_pos=*/nullptr);
}

}  // namespace

bool Operator<FlashAttnVarlenFunc, Device::Type::kKunlun, 16>::supports(
    const Tensor q, const Tensor k, const Tensor v, const Tensor cu_seqlens_q,
    const Tensor cu_seqlens_k, const std::optional<Tensor> alibi_slopes,
    const std::optional<Tensor> block_table, const int64_t max_seqlen_q,
    const int64_t max_seqlen_k, const double dropout_p,
    const std::optional<double> softmax_scale, const bool causal,
    const std::vector<int64_t> window_size, const double softcap,
    const bool deterministic, const bool return_attn_probs, Tensor out,
    std::optional<Tensor> softmax_lse, std::optional<Tensor> s_dmask) {
  // This provider serves varlen prefill over a paged KV cache. Dense varlen
  // stays on the unfused path.
  if (!block_table) {
    return false;
  }
  if (alibi_slopes || dropout_p != 0.0 || softcap != 0.0 || deterministic ||
      return_attn_probs || softmax_lse || s_dmask ||
      window_size != std::vector<int64_t>{-1, -1}) {
    return false;
  }
  if (!FlashAttnVarlenFunc::supports(
          q, k, v, cu_seqlens_q, cu_seqlens_k, alibi_slopes, block_table,
          max_seqlen_q, max_seqlen_k, dropout_p, softmax_scale, causal,
          window_size, softcap, deterministic, return_attn_probs, out,
          softmax_lse, s_dmask)) {
    return false;
  }
  const bool out_dense = out.stride(0) == out.size(1) * out.size(2) &&
                         out.stride(1) == static_cast<int64_t>(out.size(2));
  return kunlun_layout::HeadMajorDenseCache(k) &&
         kunlun_layout::HeadMajorDenseCache(v) && out_dense &&
         q.size(2) % 4 == 0 && k.size(-1) == q.size(2) &&
         v.size(-1) == q.size(2) && kunlun_layout::WordAligned(q) &&
         kunlun_layout::WordAligned(k) && kunlun_layout::WordAligned(v) &&
         kunlun_layout::WordAligned(out) &&
         (q.dtype() == DataType::kBFloat16 || q.dtype() == DataType::kFloat16);
}

void Operator<FlashAttnVarlenFunc, Device::Type::kKunlun, 16>::operator()(
    const Tensor q, const Tensor k, const Tensor v, const Tensor cu_seqlens_q,
    const Tensor cu_seqlens_k, const std::optional<Tensor> alibi_slopes,
    const std::optional<Tensor> block_table, const int64_t max_seqlen_q,
    const int64_t max_seqlen_k, const double dropout_p,
    const std::optional<double> softmax_scale, const bool causal,
    const std::vector<int64_t> window_size, const double softcap,
    const bool deterministic, const bool return_attn_probs, Tensor out,
    std::optional<Tensor> softmax_lse, std::optional<Tensor> s_dmask) const {
  assert((!alibi_slopes && dropout_p == 0.0 && softcap == 0.0 &&
          !deterministic && !return_attn_probs && !softmax_lse && !s_dmask &&
          window_size == std::vector<int64_t>{-1, -1}) &&
         "kunlun FlashAttnVarlenFunc received an unsupported option");
  assert(block_table &&
         "kunlun FlashAttnVarlenFunc requires a paged KV cache "
         "(block_table)");
  assert(kunlun_layout::HeadMajorDenseCache(k) &&
         kunlun_layout::HeadMajorDenseCache(v) &&
         "kunlun FlashAttnVarlenFunc requires dense head-major caches");
  assert(out.stride(0) == out.size(1) * out.size(2) &&
         out.stride(1) == static_cast<int64_t>(out.size(2)) &&
         "kunlun FlashAttnVarlenFunc requires a dense output");
  assert(kunlun_layout::WordAligned(q) && kunlun_layout::WordAligned(k) &&
         kunlun_layout::WordAligned(v) && kunlun_layout::WordAligned(out) &&
         "kunlun FlashAttnVarlenFunc requires 8-byte aligned pointers");
  assert(
      (q.dtype() == DataType::kBFloat16 || q.dtype() == DataType::kFloat16) &&
      "kunlun FlashAttnVarlenFunc requires 16-bit query dtype");

  const int64_t batch = cu_seqlens_q.size(0) - 1;
  const int64_t head_num = q.size(1);
  const int64_t head_dim = q.size(2);
  const int64_t kv_head_num = k.size(-2);
  const float scale = static_cast<float>(
      softmax_scale.value_or(1.0 / std::sqrt(static_cast<double>(head_dim))));
  const float alpha = scale * std::sqrt(static_cast<double>(head_dim));

  int rc;
  if (q.dtype() == DataType::kBFloat16) {
    rc = VarlenRun<bfloat16>(stream_, q, k, v, cu_seqlens_q, cu_seqlens_k,
                             *block_table, out, batch, max_seqlen_q,
                             max_seqlen_k, head_num, kv_head_num, head_dim,
                             alpha, causal);
  } else {
    rc =
        VarlenRun<float16>(stream_, q, k, v, cu_seqlens_q, cu_seqlens_k,
                           *block_table, out, batch, max_seqlen_q, max_seqlen_k,
                           head_num, kv_head_num, head_dim, alpha, causal);
  }
  if (rc != 0) {
    throw std::runtime_error("kunlun flash_attention_context_vllm failed, rc=" +
                             std::to_string(rc));
  }
}

}  // namespace infini::ops
