#include "linked/torch/iluvatar/ops/map_decode_request_block_indices/vllm_iluvatar.h"

namespace pyinfer::perf {
at::Tensor map_decode_request_block_indices_to_global_blocks(
    const at::Tensor& req_id, const at::Tensor& block_table,
    const at::Tensor& token_indices, long block_size,
    std::optional<at::Tensor> output);
}  // namespace pyinfer::perf

namespace infini::ops::linked::torch::iluvatar {

void VllmIluvatarMapDecodeRequestBlockIndices::Call(at::Tensor req_id,
                                                    at::Tensor block_table,
                                                    at::Tensor token_indices,
                                                    int64_t block_size,
                                                    at::Tensor output) {
  auto result =
      pyinfer::perf::map_decode_request_block_indices_to_global_blocks(
          req_id, block_table, token_indices, block_size, output);
  if (!result.is_same(output)) {
    output.copy_(result);
  }
}

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

template class TorchMapDecodeRequestBlockIndices<
    ::infini::ops::linked::torch::iluvatar::
        VllmIluvatarMapDecodeRequestBlockIndices>;

}  // namespace infini::ops::linked::torch
