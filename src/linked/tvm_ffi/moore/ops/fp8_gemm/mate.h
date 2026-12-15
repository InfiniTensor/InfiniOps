#ifndef INFINI_OPS_LINKED_TVM_FFI_MOORE_FP8_GEMM_MATE_H_
#define INFINI_OPS_LINKED_TVM_FFI_MOORE_FP8_GEMM_MATE_H_

#include <memory>
#include <mutex>

#include "base/fp8_gemm.h"

namespace infini::ops {
template <>
class Operator<Fp8Gemm, Device::Type::kMoore, 16> : public Fp8Gemm {
 public:
  static bool supports(const Tensor a, const Tensor b, const Tensor a_scale,
                       const Tensor b_scale, const Tensor out) {
    return Valid(a, b, a_scale, b_scale, out) && a.IsContiguous() &&
           b.IsContiguous() && a_scale.IsContiguous() &&
           b_scale.IsContiguous() && out.IsContiguous();
  }

  bool capture_safe() const override { return true; }

  Operator(const Tensor a, const Tensor b, const Tensor a_scale,
           const Tensor b_scale, Tensor out);
  ~Operator() override;
  void operator()(const Tensor a, const Tensor b, const Tensor a_scale,
                  const Tensor b_scale, Tensor out) const override;

 private:
  struct MateState;
  mutable std::unique_ptr<MateState> state_;
  mutable std::mutex mutex_;
};
}  // namespace infini::ops
#endif
