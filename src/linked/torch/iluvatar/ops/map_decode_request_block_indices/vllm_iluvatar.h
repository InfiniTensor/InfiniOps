#ifndef INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_MAP_DECODE_REQUEST_BLOCK_INDICES_VLLM_ILUVATAR_H_
#define INFINI_OPS_LINKED_TORCH_ILUVATAR_OPS_MAP_DECODE_REQUEST_BLOCK_INDICES_VLLM_ILUVATAR_H_

#include <utility>

#include "linked/torch/ops/map_decode_request_block_indices.h"
#include "torch/iluvatar/c10.h"

namespace infini::ops::linked::torch::iluvatar {

struct VllmIluvatarMapDecodeRequestBlockIndices : C10<Device::Type::kIluvatar> {
  static void Call(at::Tensor req_id, at::Tensor block_table,
                   at::Tensor token_indices, int64_t block_size,
                   at::Tensor output);
};

}  // namespace infini::ops::linked::torch::iluvatar

namespace infini::ops::linked::torch {

extern template class TorchMapDecodeRequestBlockIndices<
    ::infini::ops::linked::torch::iluvatar::
        VllmIluvatarMapDecodeRequestBlockIndices>;

}  // namespace infini::ops::linked::torch

namespace infini::ops {

template <>
class Operator<MapDecodeRequestBlockIndices, Device::Type::kIluvatar, 16>
    : public linked::torch::TorchMapDecodeRequestBlockIndices<
          linked::torch::iluvatar::VllmIluvatarMapDecodeRequestBlockIndices> {
 public:
  bool capture_safe() const override { return true; }
  using linked::torch::TorchMapDecodeRequestBlockIndices<
      linked::torch::iluvatar::VllmIluvatarMapDecodeRequestBlockIndices>::
      TorchMapDecodeRequestBlockIndices;
  using linked::torch::TorchMapDecodeRequestBlockIndices<
      linked::torch::iluvatar::VllmIluvatarMapDecodeRequestBlockIndices>::
  operator();
};

}  // namespace infini::ops

#endif
