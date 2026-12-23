#include "linked/torch/iluvatar/ops/paged_attention_mla/vllm_iluvatar.h"

#include <stdexcept>

namespace pyinfer::cuinfer {
at::Tensor vllm_paged_attention_mla(at::Tensor& output, at::Tensor& query,
                                    at::Tensor& kv_cache, double scale,
                                    at::Tensor& block_tables,
                                    at::Tensor& context_lens,
                                    long max_context_len, bool,
                                    at::Tensor& softmax_lse);
}  // namespace pyinfer::cuinfer

namespace infini::ops::linked::torch::iluvatar {

void VllmIluvatarPagedAttentionMla::Call(at::Tensor output, at::Tensor query,
                                         at::Tensor kv_cache, double scale,
                                         at::Tensor block_tables,
                                         at::Tensor context_lens,
                                         int64_t max_context_len,
                                         at::Tensor softmax_lse) {
  cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  const bool use_cuda_graph =
      cudaStreamIsCapturing(stream, &capture_status) == cudaSuccess &&
      capture_status != cudaStreamCaptureStatusNone;

  const int64_t block_size = kv_cache.size(1);
  if (block_size == 16) {
    (void)pyinfer::cuinfer::vllm_paged_attention_mla(
        output, query, kv_cache, scale, block_tables, context_lens,
        max_context_len, use_cuda_graph, softmax_lse);
    return;
  }
  if (block_size <= 0 || (block_size % 16) != 0) {
    throw std::invalid_argument(
        "VllmIluvatarPagedAttentionMla requires kv_cache block_size to be a "
        "positive multiple of 16");
  }
  const int64_t factor = block_size / 16;
  auto kv_cache_16 =
      kv_cache.view({kv_cache.size(0) * factor, 16, kv_cache.size(2)});
  auto offsets = at::arange(0, factor, block_tables.options());
  auto block_tables_16 =
      (block_tables.clamp_min(0).unsqueeze(-1) * factor + offsets)
          .reshape({block_tables.size(0), block_tables.size(1) * factor})
          .contiguous();
  (void)pyinfer::cuinfer::vllm_paged_attention_mla(
      output, query, kv_cache_16, scale, block_tables_16, context_lens,
      max_context_len, use_cuda_graph, softmax_lse);
}

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

template class TorchPagedAttentionMla<
    ::infini::ops::linked::torch::iluvatar::VllmIluvatarPagedAttentionMla>;

}  // namespace infini::ops::linked::torch
