#include "linked/torch/iluvatar/ops/map_prefill_request_block_indices/vllm_iluvatar.h"

#include <vector>

namespace pyinfer::perf {
std::vector<at::Tensor> map_prefill_request_block_indices_to_global_blocks(
    const at::Tensor& req_id, const at::Tensor& block_table,
    const at::Tensor& token_indices, long block_size,
    bool has_prefill_workspace,
    std::optional<at::Tensor> prefill_workspace_request_ids,
    std::optional<at::Tensor> prefill_workspace_starts, bool,
    std::optional<at::Tensor> output);
}  // namespace pyinfer::perf

namespace infini::ops::linked::torch::iluvatar {

void VllmIluvatarMapPrefillRequestBlockIndices::Call(
    at::Tensor req_id, at::Tensor block_table, at::Tensor token_indices,
    int64_t block_size, bool has_prefill_workspace,
    std::optional<at::Tensor> prefill_workspace_request_ids,
    std::optional<at::Tensor> prefill_workspace_starts, at::Tensor output) {
  auto result =
      pyinfer::perf::map_prefill_request_block_indices_to_global_blocks(
          req_id, block_table, token_indices, block_size, has_prefill_workspace,
          prefill_workspace_request_ids, prefill_workspace_starts, false,
          output);
  if (!result.empty() && !result.front().is_same(output)) {
    output.copy_(result.front());
  }
}

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

template class TorchMapPrefillRequestBlockIndices<
    ::infini::ops::linked::torch::iluvatar::
        VllmIluvatarMapPrefillRequestBlockIndices>;

}  // namespace infini::ops::linked::torch
