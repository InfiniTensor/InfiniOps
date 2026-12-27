#ifndef INFINI_OPS_LINKED_TVM_FFI_MOORE_FP8_GROUPED_GEMM_MATE_H_
#define INFINI_OPS_LINKED_TVM_FFI_MOORE_FP8_GROUPED_GEMM_MATE_H_

#include <memory>
#include <mutex>

#include "base/fp8_grouped_gemm.h"

namespace infini::ops {
template <>
class Operator<Fp8GroupedGemm, Device::Type::kMoore, 16>
    : public Fp8GroupedGemm {
 public:
  Operator(const Tensor a, const Tensor b, const Tensor a_scale,
           const Tensor b_scale, const Tensor experts, Tensor out);
  ~Operator() override;
  void operator()(const Tensor a, const Tensor b, const Tensor a_scale,
                  const Tensor b_scale, const Tensor experts,
                  Tensor out) const override;

 private:
  struct MateState;
  mutable std::unique_ptr<MateState> state_;
  mutable std::mutex mutex_;
};
}  // namespace infini::ops
#endif
