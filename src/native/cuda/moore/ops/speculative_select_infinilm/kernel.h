#ifndef INFINI_OPS_MOORE_SPECULATIVE_SELECT_INFINILM_KERNEL_H_
#define INFINI_OPS_MOORE_SPECULATIVE_SELECT_INFINILM_KERNEL_H_

#include "base/speculative_select_infinilm.h"
#include "kernel.cuh"

namespace infini::ops {

template <>
class Operator<SpeculativeSelectInfinilm, Device::Type::kMoore>
    : public SpeculativeSelectInfinilm {
 public:
  using SpeculativeSelectInfinilm::SpeculativeSelectInfinilm;

  void operator()(const Tensor accepted, const Tensor sampled,
                  const Tensor hidden, Tensor next, Tensor seed,
                  Tensor out) const override {
    moore_speculative_select_detail::
        Select<<<sampled.size(0), 256, 0, static_cast<musaStream_t>(stream_)>>>(
            static_cast<const int64_t*>(accepted.data()),
            static_cast<const int64_t*>(sampled.data()),
            static_cast<const uint16_t*>(hidden.data()), sampled.size(1),
            hidden.size(2) * hidden.size(3), static_cast<int64_t*>(next.data()),
            static_cast<int64_t*>(seed.data()),
            static_cast<uint16_t*>(out.data()));
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess);
  }
};

}  // namespace infini::ops

#endif
