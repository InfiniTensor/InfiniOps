#ifndef INFINI_OPS_MOORE_SPECULATIVE_ACCEPT_INFINILM_KERNEL_H_
#define INFINI_OPS_MOORE_SPECULATIVE_ACCEPT_INFINILM_KERNEL_H_

#include "base/speculative_accept_infinilm.h"
#include "kernel.cuh"

namespace infini::ops {

template <>
class Operator<SpeculativeAcceptInfinilm, Device::Type::kMoore>
    : public SpeculativeAcceptInfinilm {
 public:
  using SpeculativeAcceptInfinilm::SpeculativeAcceptInfinilm;

  void operator()(const Tensor draft, const Tensor verified,
                  const Tensor limits, Tensor out) const override {
    moore_speculative_accept_detail::
        Accept<<<draft.size(0), 32, 0, static_cast<musaStream_t>(stream_)>>>(
            static_cast<const int64_t*>(draft.data()),
            static_cast<const int64_t*>(verified.data()),
            static_cast<const int64_t*>(limits.data()), draft.size(1),
            limits.size(1), static_cast<int64_t*>(out.data()));
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess);
  }
};

}  // namespace infini::ops

#endif
