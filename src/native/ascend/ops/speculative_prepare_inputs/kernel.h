#ifndef INFINI_OPS_ASCEND_SPECULATIVE_PREPARE_INPUTS_KERNEL_H_
#define INFINI_OPS_ASCEND_SPECULATIVE_PREPARE_INPUTS_KERNEL_H_

#include <stdexcept>

#include "aclrtlaunch_speculative_prepare_inputs.h"
#include "base/speculative_prepare_inputs.h"
#include "native/ascend/error_.h"
#include "operator.h"

namespace infini::ops {

template <>
class Operator<SpeculativePrepareInputs, Device::Type::kAscend, 0>
    : public SpeculativePrepareInputs {
 public:
  static bool supports(const Tensor cumulative_drafts,
                       const Tensor valid_counts, const Tensor query_offsets,
                       Tensor indices, Tensor rejected) {
    const auto device = valid_counts.device();
    const auto requests = valid_counts.numel();
    return device.type() == Device::Type::kAscend && requests > 0 &&
           is_vector(indices, device, requests) &&
           is_vector(rejected, device, requests) &&
           is_vector(cumulative_drafts, device, requests) &&
           is_vector(valid_counts, device, requests) &&
           is_vector(query_offsets, device, requests + 1);
  }

  Operator(const Tensor cumulative_drafts, const Tensor valid_counts,
           const Tensor query_offsets, Tensor indices, Tensor rejected)
      : SpeculativePrepareInputs(cumulative_drafts, valid_counts, query_offsets,
                                 indices, rejected) {
    if (!supports(cumulative_drafts, valid_counts, query_offsets, indices,
                  rejected)) {
      throw std::invalid_argument(
          "unsupported Ascend speculative draft inputs");
    }
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor cumulative_drafts, const Tensor valid_counts,
                  const Tensor query_offsets, Tensor indices,
                  Tensor rejected) const override {
    ascend::CheckAcl(
        aclrtlaunch_speculative_prepare_inputs(
            1, static_cast<aclrtStream>(stream_), indices.data(),
            rejected.data(), const_cast<void*>(cumulative_drafts.data()),
            const_cast<void*>(valid_counts.data()),
            const_cast<void*>(query_offsets.data()),
            static_cast<int64_t>(valid_counts.numel())),
        "Ascend speculative draft inputs");
  }

 private:
  static bool is_vector(const Tensor& tensor, Device device, size_t size) {
    return tensor.device() == device && tensor.dtype() == DataType::kInt32 &&
           tensor.ndim() == 1 && tensor.numel() == size &&
           tensor.IsContiguous();
  }
};

}  // namespace infini::ops

#endif
