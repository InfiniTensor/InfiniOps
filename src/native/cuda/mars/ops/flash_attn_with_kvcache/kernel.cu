#include "cascade.cuh"
#include "native/cuda/mars/ops/flash_attn_with_kvcache/kernel.h"

namespace infini::ops {

void Operator<FlashAttnWithKvcache, Device::Type::kMars, 0>::operator()(
    const Tensor, Tensor, Tensor, const std::optional<Tensor>,
    const std::optional<Tensor>, const std::optional<Tensor>,
    const std::optional<Tensor>, const int64_t, const std::optional<Tensor>,
    const std::optional<Tensor>, const std::optional<Tensor>,
    const std::optional<Tensor>, const std::optional<double>, const bool,
    const std::vector<int64_t>, const double, const bool, const int64_t,
    const bool, Tensor, std::optional<Tensor>) const {
  throw std::invalid_argument(
      "Mars FlashAttnWithKvcache requires tensor cache_seqlens");
}

void Operator<FlashAttnWithKvcache, Device::Type::kMars, 0>::operator()(
    const Tensor q, Tensor k_cache, Tensor v_cache,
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
    std::optional<Tensor> softmax_lse) const {
  if (!cache_seqlens.has_value() || !block_table.has_value())
    throw std::invalid_argument(
        "Mars FlashAttnWithKvcache requires paged cache metadata");
  if (k || v || rotary_cos || rotary_sin || cache_batch_idx || cache_leftpad ||
      alibi_slopes || softmax_lse || return_softmax_lse || softcap != 0.0 ||
      num_splits < 0)
    throw std::invalid_argument(
        "Mars FlashAttnWithKvcache supports inference-only paged attention");
  if (q.dtype() != DataType::kFloat16 && q.dtype() != DataType::kBFloat16)
    throw std::invalid_argument(
        "Mars FlashAttnWithKvcache requires float16 or bfloat16");

  Tensor_t hc_q = mars_flash_attn::MakeHcTensor(q);
  Tensor_t hc_k_cache = mars_flash_attn::MakeHcTensor(k_cache);
  Tensor_t hc_v_cache = mars_flash_attn::MakeHcTensor(v_cache);
  Tensor_t hc_out = mars_flash_attn::MakeHcTensor(out);
  Tensor_t hc_seqlens = mars_flash_attn::MakeHcTensor(*cache_seqlens);
  Tensor_t hc_block_table = mars_flash_attn::MakeHcTensor(*block_table);
  if (!workspace_)
    throw std::invalid_argument(
        "Mars FlashAttnWithKvcache requires a softmax_lse workspace");
  const int batch = static_cast<int>(q.size(0));
  const int heads = static_cast<int>(q.size(2));
  const int query_length = static_cast<int>(q.size(1));
  Tensor_t hc_softmax_lse =
      make_tensor3d(workspace_, HCFLASHATTN_DATATYPE_FP32, batch, heads,
                    query_length, heads * query_length, query_length, 1);
  if (can_cascade() && q.dtype() == DataType::kBFloat16 &&
      block_table->dtype() == DataType::kInt32 &&
      cache_seqlens->dtype() == DataType::kInt32 &&
      block_table->stride(0) == block_table->size(1) &&
      block_table->stride(1) == 1 && cache_seqlens->stride(0) == 1 &&
      out.stride(0) == heads * 128 && out.stride(2) == 128 &&
      out.stride(3) == 1 && window_size.at(0) == -1 &&
      (window_size.at(1) == -1 || causal)) {
    const int rows = batch * heads, aligned = (rows + 63) / 64 * 64;
    const int width = block_table->size(1);
    auto stream = mars_flash_attn::ToHcStream(stream_);
    auto* tail_lse = static_cast<float*>(workspace_);
    auto* prefix_lse = tail_lse + aligned;
    auto* meta = reinterpret_cast<int*>(prefix_lse + aligned);
    auto* prefix = reinterpret_cast<__hpcc_bfloat16*>(meta + 2304);
    const auto* table = static_cast<const int*>(block_table->data());
    mars_flash_attn::SplitPages<<<1, 256, 0, stream>>>(
        table, static_cast<const int*>(cache_seqlens->data()), batch, width,
        meta);
    // All the queries can attend to the shared prefix without a causal mask.
    Tensor_t pq = make_tensor4d(
        const_cast<void*>(q.data()), HCFLASHATTN_DATATYPE_BF16, 1, batch, heads,
        128, batch * q.stride(0), q.stride(0), q.stride(2), 1);
    Tensor_t po = make_tensor4d(prefix, HCFLASHATTN_DATATYPE_BF16, 1, batch,
                                heads, 128, rows * 128, heads * 128, 128, 1);
    Tensor_t pl = make_tensor3d(prefix_lse, HCFLASHATTN_DATATYPE_FP32, 1, heads,
                                batch, rows, batch, 1);
    Tensor_t pn = make_tensor1d(meta, HCFLASHATTN_DATATYPE_INT32, 1, 1);
    Tensor_t pt = make_tensor2d(const_cast<int*>(table),
                                HCFLASHATTN_DATATYPE_INT32, 1, width, width, 1);
    Tensor_t tn =
        make_tensor1d(meta + 64, HCFLASHATTN_DATATYPE_INT32, batch, 1);
    Tensor_t tt = make_tensor2d(meta + 128, HCFLASHATTN_DATATYPE_INT32, batch,
                                width, width, 1);
    const float scale =
        mars_flash_attn::SoftmaxScaleOrDefault(softmax_scale, 128);
    const int parts = prefix_splits();
    auto* accum = reinterpret_cast<float*>(prefix) + rows * 64;
    Tensor_t ls = make_tensor4d(accum, HCFLASHATTN_DATATYPE_FP32, parts, 1,
                                heads, batch, rows, rows, batch, 1);
    Tensor_t os = make_tensor5d(
        accum + parts * aligned, HCFLASHATTN_DATATYPE_FP32, parts, 1, heads,
        batch, 128, rows * 128, rows * 128, batch * 128, 128, 1);
    // Reuse the prefix scratch on the same stream. Short tails need fewer
    // splits.
    const int tail = parts == 16 ? (batch == 4 ? 8 : 4) : 1;
    Tensor_t tls = nullptr, tos = nullptr;
    if (tail > 1) {
      tls = make_tensor4d(accum, HCFLASHATTN_DATATYPE_FP32, tail, batch, heads,
                          1, rows, heads, 1, 1);
      tos = make_tensor5d(accum + parts * aligned, HCFLASHATTN_DATATYPE_FP32,
                          tail, batch, heads, 1, 128, rows * 128, heads * 128,
                          128, 128, 1);
    }
    auto run = [&](Tensor_t query, Tensor_t lengths, Tensor_t pages,
                   Tensor_t lse, Tensor_t result) {
      return mha_fwd_kvcache(query, hc_k_cache, hc_v_cache, nullptr, nullptr,
                             lengths, nullptr, nullptr, nullptr, pages, nullptr,
                             lse, result, scale, false, -1, -1, false, stream,
                             query == pq ? parts : tail, query == pq ? ls : tls,
                             query == pq ? os : tos, nullptr);
    };
    const auto a = run(pq, pn, pt, pl, po);
    const auto b = run(hc_q, tn, tt, hc_softmax_lse, hc_out);
    if (tail > 1) {
      mars_flash_attn::ReleaseHcTensor(tls);
      mars_flash_attn::ReleaseHcTensor(tos);
    }
    for (auto t :
         {ls, os, pq, po, pl, pn, pt, tn, tt, hc_softmax_lse, hc_block_table,
          hc_seqlens, hc_out, hc_v_cache, hc_k_cache, hc_q})
      mars_flash_attn::ReleaseHcTensor(t);
    mars_flash_attn::CheckHcStatus(a, "shared prefix");
    mars_flash_attn::CheckHcStatus(b, "private tail");
    mars_flash_attn::MergePages<<<rows, 128, 0, stream>>>(
        meta, prefix_lse, tail_lse, prefix,
        static_cast<__hpcc_bfloat16*>(out.data()), batch, heads);
    return;
  }
  const int parts = splits();
  Tensor_t lse_accum = nullptr, out_accum = nullptr;
  if (parts > 1) {
    const int rows = batch * heads;
    const int aligned = (rows + 63) / 64 * 64;
    auto* ptr = static_cast<float*>(workspace_) + aligned;
    lse_accum = make_tensor4d(ptr, HCFLASHATTN_DATATYPE_FP32, parts, batch,
                              heads, 1, rows, heads, 1, 1);
    out_accum = make_tensor5d(ptr + parts * aligned, HCFLASHATTN_DATATYPE_FP32,
                              parts, batch, heads, 1, 128, rows * 128,
                              heads * 128, 128, 128, 1);
  }
  const float scale = mars_flash_attn::SoftmaxScaleOrDefault(
      softmax_scale, static_cast<std::size_t>(q.size(3)));

  const auto status = mha_fwd_kvcache(
      hc_q, hc_k_cache, hc_v_cache, nullptr, nullptr, hc_seqlens, nullptr,
      nullptr, nullptr, hc_block_table, nullptr, hc_softmax_lse, hc_out, scale,
      causal, static_cast<int>(window_size.at(0)),
      static_cast<int>(window_size.at(1)), rotary_interleaved,
      mars_flash_attn::ToHcStream(stream_ ? stream_ : nullptr), parts,
      lse_accum, out_accum, nullptr);

  if (parts > 1) {
    mars_flash_attn::ReleaseHcTensor(out_accum);
    mars_flash_attn::ReleaseHcTensor(lse_accum);
  }
  mars_flash_attn::ReleaseHcTensor(hc_softmax_lse);
  mars_flash_attn::ReleaseHcTensor(hc_block_table);
  mars_flash_attn::ReleaseHcTensor(hc_seqlens);
  mars_flash_attn::ReleaseHcTensor(hc_out);
  mars_flash_attn::ReleaseHcTensor(hc_v_cache);
  mars_flash_attn::ReleaseHcTensor(hc_k_cache);
  mars_flash_attn::ReleaseHcTensor(hc_q);
  mars_flash_attn::CheckHcStatus(status, "mha_fwd_kvcache");
}

}  // namespace infini::ops
