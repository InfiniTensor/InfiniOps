#pragma once
#include <ATen/ATen.h>
#include <ATen/core/Generator.h>
#include <optional>
#include <vector>
#include "../linked_torch/output_writeback.h"

// Frozen MetaX 3.3.0.2 C++ ABI, including its mutable extension argument.
std::vector<at::Tensor> mha_fwd_kvcache(
    at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
    std::optional<const at::Tensor>& k, std::optional<const at::Tensor>& v,
    std::optional<const at::Tensor>& cache_seqlens,
    std::optional<const at::Tensor>& rotary_cos,
    std::optional<const at::Tensor>& rotary_sin,
    std::optional<const at::Tensor>& cache_batch_idx,
    std::optional<const at::Tensor>& cache_leftpad,
    std::optional<at::Tensor>& block_table,
    std::optional<at::Tensor>& alibi_slopes, std::optional<at::Tensor>& out,
    float softmax_scale, bool causal, int window_size_left,
    int window_size_right, float softcap, bool rotary_interleaved,
    int num_splits, std::optional<at::Tensor>& flash_attn_mars_ext);

namespace infini::ops::metax::linked_kv_attention {
inline at::Tensor scalar_cache_lengths(const at::Tensor &q,int64_t batch,int64_t length) {
  return at::full({batch},length,at::TensorOptions().dtype(at::kInt).device(q.device()));
}
inline std::vector<at::Tensor> submit(
    at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
    std::optional<const at::Tensor>& k, std::optional<const at::Tensor>& v,
    std::optional<const at::Tensor>& cache_seqlens,
    std::optional<const at::Tensor>& rotary_cos,
    std::optional<const at::Tensor>& rotary_sin,
    std::optional<const at::Tensor>& cache_batch_idx,
    std::optional<const at::Tensor>& cache_leftpad,
    std::optional<at::Tensor>& block_table,
    std::optional<at::Tensor>& alibi_slopes, std::optional<at::Tensor>& out,
    float softmax_scale, bool causal, int window_size_left,
    int window_size_right, float softcap, bool rotary_interleaved,
    int num_splits, std::optional<at::Tensor>& flash_attn_mars_ext) {
  return ::mha_fwd_kvcache(
        q, k_cache, v_cache, k, v, cache_seqlens, rotary_cos, rotary_sin,
        cache_batch_idx, cache_leftpad, block_table, alibi_slopes, out,
        softmax_scale, causal, window_size_left, window_size_right, softcap,
        rotary_interleaved, num_splits, flash_attn_mars_ext);
}
inline void finish(const std::vector<at::Tensor> &result,at::Tensor &out,
                   const std::optional<at::Tensor> &lse,const char *error) {
  linked_torch::write_outputs(result,lse?2U:1U,error,
      [&](const at::Tensor &value){out.copy_(value);},
      [&](const auto &values){if(lse)lse->copy_(values[1]);});
}
} // namespace infini::ops::metax::linked_kv_attention
