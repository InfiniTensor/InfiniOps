#ifndef INFINI_OPS_ASCEND_SPECULATIVE_PREPARE_SINGLE_DRAFT_KERNEL_H_
#define INFINI_OPS_ASCEND_SPECULATIVE_PREPARE_SINGLE_DRAFT_KERNEL_H_

#include <stdexcept>

#include "aclrtlaunch_speculative_prepare_single_draft.h"
#include "base/speculative_prepare_single_draft.h"
#include "native/ascend/error_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<SpeculativePrepareSingleDraft, Device::Type::kAscend, 0>
    : public SpeculativePrepareSingleDraft {
 public:
  static bool supports(const Tensor slots, const Tensor input_ids,
                       const Tensor target_ids, Tensor masked_slots,
                       Tensor indices) {
    const auto device = slots.device();
    const auto requests = indices.numel();
    const auto row_shape = Tensor::Shape{2 * requests};
    auto is_vector = [&](const Tensor& tensor, DataType dtype,
                         const Tensor::Shape& shape) {
      return tensor.device() == device && tensor.dtype() == dtype &&
             tensor.shape() == shape && tensor.IsContiguous();
    };
    return device.type() == Device::Type::kAscend && requests > 0 &&
           requests <= 16 &&
           is_vector(indices, DataType::kInt32, Tensor::Shape{requests}) &&
           is_vector(masked_slots, DataType::kInt64, row_shape) &&
           is_vector(slots, DataType::kInt64, row_shape) &&
           is_vector(input_ids, DataType::kInt64, row_shape) &&
           is_vector(target_ids, DataType::kInt64, row_shape);
  }

  Operator(const Tensor slots, const Tensor input_ids, const Tensor target_ids,
           Tensor masked_slots, Tensor indices)
      : SpeculativePrepareSingleDraft(slots, input_ids, target_ids,
                                      masked_slots, indices) {
    if (!supports(slots, input_ids, target_ids, masked_slots, indices)) {
      throw std::invalid_argument("unsupported single-draft input layout");
    }
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor slots, const Tensor input_ids,
                  const Tensor target_ids, Tensor masked_slots,
                  Tensor indices) const override {
    ascend::CheckAcl(
        aclrtlaunch_speculative_prepare_single_draft(
            1, static_cast<aclrtStream>(stream_), masked_slots.data(),
            indices.data(), const_cast<void*>(slots.data()),
            const_cast<void*>(input_ids.data()),
            const_cast<void*>(target_ids.data()),
            static_cast<int64_t>(indices.numel())),
        "Ascend single-draft input preparation");
  }
};

}  // namespace infini::ops

#endif
