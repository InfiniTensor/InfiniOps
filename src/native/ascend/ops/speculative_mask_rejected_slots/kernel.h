#ifndef INFINI_OPS_ASCEND_SPECULATIVE_MASK_REJECTED_SLOTS_KERNEL_H_
#define INFINI_OPS_ASCEND_SPECULATIVE_MASK_REJECTED_SLOTS_KERNEL_H_

#include <stdexcept>

#include "aclrtlaunch_speculative_mask_rejected_slots.h"
#include "base/speculative_mask_rejected_slots.h"
#include "native/ascend/error_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<SpeculativeMaskRejectedSlots, Device::Type::kAscend, 0>
    : public SpeculativeMaskRejectedSlots {
 public:
  static bool supports(const Tensor slots, const Tensor accepted_counts,
                       Tensor output) {
    const auto device = slots.device();
    return device.type() == Device::Type::kAscend &&
           accepted_counts.device() == device && output.device() == device &&
           accepted_counts.ndim() == 1 && accepted_counts.numel() > 0 &&
           accepted_counts.dtype() == DataType::kInt32 &&
           accepted_counts.IsContiguous() && slots.IsContiguous() &&
           output.IsContiguous() && slots.dtype() == DataType::kInt64 &&
           output.dtype() == DataType::kInt64 &&
           output.shape() == slots.shape() &&
           slots.shape() == Tensor::Shape{2 * accepted_counts.numel()};
  }

  Operator(const Tensor slots, const Tensor accepted_counts, Tensor output)
      : SpeculativeMaskRejectedSlots(slots, accepted_counts, output) {
    if (!supports(slots, accepted_counts, output)) {
      throw std::invalid_argument("unsupported Ascend speculative slot layout");
    }
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor slots, const Tensor accepted_counts,
                  Tensor output) const override {
    ascend::CheckAcl(aclrtlaunch_speculative_mask_rejected_slots(
                         1, static_cast<aclrtStream>(stream_), output.data(),
                         const_cast<void*>(slots.data()),
                         const_cast<void*>(accepted_counts.data()),
                         static_cast<int64_t>(accepted_counts.numel())),
                     "Ascend speculative slot mask");
  }
};

}  // namespace infini::ops

#endif
