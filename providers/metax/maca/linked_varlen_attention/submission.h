#pragma once
#include <ATen/ATen.h>
#include <ATen/core/Generator.h>
#include <optional>
#include <vector>
#include "../linked_torch/output_writeback.h"

// Frozen MetaX 3.3.0.2 C++ ABI, including its mutable extension argument.
std::vector<at::Tensor> mha_varlen_fwd(
    at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    std::optional<at::Tensor>& out, const at::Tensor& cu_seqlens_q,
    const at::Tensor& cu_seqlens_k, std::optional<at::Tensor>& seqused_k,
    std::optional<const at::Tensor>& leftpad_k,
    std::optional<at::Tensor>& block_table,
    std::optional<at::Tensor>& alibi_slopes, int max_seqlen_q, int max_seqlen_k,
    float dropout_p, float softmax_scale, bool zero_tensors, bool causal,
    int window_size_left, int window_size_right, float softcap,
    bool return_softmax, std::optional<at::Generator> generator,
    std::optional<at::Tensor>& flash_attn_mars_ext);

namespace infini::ops::metax::linked_varlen_attention {
inline std::vector<at::Tensor> submit(
    at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    std::optional<at::Tensor>& out, const at::Tensor& cu_seqlens_q,
    const at::Tensor& cu_seqlens_k, std::optional<at::Tensor>& seqused_k,
    std::optional<const at::Tensor>& leftpad_k,
    std::optional<at::Tensor>& block_table,
    std::optional<at::Tensor>& alibi_slopes, int max_seqlen_q, int max_seqlen_k,
    float dropout_p, float softmax_scale, bool zero_tensors, bool causal,
    int window_size_left, int window_size_right, float softcap,
    bool return_softmax, std::optional<at::Generator> generator,
    std::optional<at::Tensor>& flash_attn_mars_ext) {
  return ::mha_varlen_fwd(q, k, v, out, cu_seqlens_q, cu_seqlens_k, seqused_k,
                            leftpad_k, block_table, alibi_slopes, max_seqlen_q,
                            max_seqlen_k, dropout_p, softmax_scale,
                            zero_tensors, causal, window_size_left,
                            window_size_right, softcap, return_softmax,
                            generator, flash_attn_mars_ext);
}
inline void finish(const std::vector<at::Tensor> &result,at::Tensor &out,
                   const std::optional<at::Tensor> &lse,
                   const std::optional<at::Tensor> &mask,const char *error) {
  linked_torch::write_outputs(result,lse?3U:1U,error,
      [&](const at::Tensor &value){out.copy_(value);},
      [&](const auto &values){if(lse){lse->copy_(values[1]);mask->copy_(values[2]);}});
}
} // namespace infini::ops::metax::linked_varlen_attention
