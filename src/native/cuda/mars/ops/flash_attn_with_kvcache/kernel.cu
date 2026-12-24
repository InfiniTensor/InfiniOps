#include "native/cuda/mars/ops/flash_attn_with_kvcache/kernel.h"
#include "native/cuda/mars/ops/flash_attn_workspace.h"

namespace infini::ops {

void Operator<FlashAttnWithKvcache, Device::Type::kMars, 0>::operator()(
    const Tensor, Tensor, Tensor, const std::optional<Tensor>,
    const std::optional<Tensor>, const std::optional<Tensor>,
    const std::optional<Tensor>, const int64_t, const std::optional<Tensor>,
    const std::optional<Tensor>, const std::optional<Tensor>,
    const std::optional<Tensor>, const std::optional<double>, const bool,
    const std::vector<int64_t>, const double, const bool, const int64_t,
    const bool, Tensor, std::optional<Tensor>) const {
  assert(false && "Mars decode requires tensor cache lengths");
  std::abort();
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
  if (!supports(q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
                cache_seqlens, cache_batch_idx, cache_leftpad, block_table,
                alibi_slopes, softmax_scale, causal, window_size, softcap,
                rotary_interleaved, num_splits, return_softmax_lse, out,
                softmax_lse)) {
    assert(false && "Unsupported Mars paged attention parameters");
    return;
  }
  if (q.device().index() != device_index_ || q.dtype() != q_dtype_ ||
      q.shape() != q_shape_ || q.strides() != q_strides_ ||
      k_cache.shape() != k_cache_shape_ ||
      k_cache.strides() != k_cache_strides_ ||
      v_cache.shape() != v_cache_shape_ ||
      v_cache.strides() != v_cache_strides_ ||
      (cache_seqlens && cache_seqlens->shape() != cache_seqlens_shape_) ||
      (cache_seqlens && cache_seqlens->strides() != cache_seqlens_strides_) ||
      (block_table && block_table->shape() != block_table_shape_) ||
      (block_table && block_table->strides() != block_table_strides_) ||
      out.shape() != out_shape_ || out.strides() != out_strides_) {
    assert(false && "Mars FlashAttention prepared metadata changed");
    std::abort();
  }
  mars_flash_attn::DeviceScope device(device_index_);
  mars_flash_attn::LseWorkspace workspace(workspace_, workspace_size_in_bytes_,
                                          workspace_size_in_bytes(),
                                          mars_flash_attn::ToHcStream(stream_));
  Tensor_t hc_q = mars_flash_attn::MakeHcTensor(q);
  Tensor_t hc_k_cache = mars_flash_attn::MakeHcTensor(k_cache);
  Tensor_t hc_v_cache = mars_flash_attn::MakeHcTensor(v_cache);
  Tensor_t hc_out = mars_flash_attn::MakeHcTensor(out);

  const int batch = static_cast<int>(q.size(0));
  const int heads = static_cast<int>(q.size(2));
  const int query_length = static_cast<int>(q.size(1));
  Tensor_t hc_softmax_lse =
      make_tensor3d(workspace.data(), HCFLASHATTN_DATATYPE_FP32, batch, heads,
                    query_length, heads * query_length, query_length, 1);
  const float scale = mars_flash_attn::SoftmaxScaleOrDefault(
      softmax_scale, static_cast<std::size_t>(q.size(3)));

  if (!block_table) {
    const auto status = mha_fwd(
        batch, query_length, heads, query_length, heads, q.size(3), hc_q,
        hc_k_cache, hc_v_cache, hc_out, nullptr, nullptr, hc_softmax_lse,
        nullptr, nullptr, 0.0f, scale, false, -1, -1,
        mars_flash_attn::ToHcStream(stream_));
    mars_flash_attn::ReleaseHcTensor(hc_softmax_lse);
    mars_flash_attn::ReleaseHcTensor(hc_out);
    mars_flash_attn::ReleaseHcTensor(hc_v_cache);
    mars_flash_attn::ReleaseHcTensor(hc_k_cache);
    mars_flash_attn::ReleaseHcTensor(hc_q);
    mars_flash_attn::CheckHcStatus(status, "mha_fwd");
    return;
  }
  Tensor_t hc_seqlens = mars_flash_attn::MakeHcTensor(*cache_seqlens);
  Tensor_t hc_block_table = mars_flash_attn::MakeHcTensor(*block_table);
  // Map automatic splitting (0) to the single-split HPCC path.
  const auto status = mha_fwd_kvcache(
      hc_q, hc_k_cache, hc_v_cache, nullptr, nullptr, hc_seqlens, nullptr,
      nullptr, nullptr, hc_block_table, nullptr, hc_softmax_lse, hc_out, scale,
      causal, static_cast<int>(window_size.at(0)),
      static_cast<int>(window_size.at(1)), rotary_interleaved,
      mars_flash_attn::ToHcStream(stream_), 1, nullptr, nullptr, nullptr);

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
