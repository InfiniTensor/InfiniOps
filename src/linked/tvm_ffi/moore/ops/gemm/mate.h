#ifndef INFINI_OPS_LINKED_TVM_FFI_MOORE_GEMM_MATE_H_
#define INFINI_OPS_LINKED_TVM_FFI_MOORE_GEMM_MATE_H_

#include <memory>
#include <mutex>

#include "base/gemm.h"

namespace infini::ops {
template <>
class Operator<Gemm, Device::Type::kMoore, 16> : public Gemm {
 public:
  static bool supports(const Tensor a, const Tensor b,
                       const std::optional<Tensor> c,
                       std::optional<float> alpha, std::optional<float> beta,
                       std::optional<int> trans_a, std::optional<int> trans_b,
                       const Tensor y);

  static bool supports(const Tensor a, const Tensor b, const Tensor y) {
    return supports(a, b, std::nullopt, std::nullopt, std::nullopt,
                    std::nullopt, std::nullopt, y);
  }

  bool capture_safe() const override { return true; }
  Operator(const Tensor a, const Tensor b, const std::optional<Tensor> c,
           std::optional<float> alpha, std::optional<float> beta,
           std::optional<int> trans_a, std::optional<int> trans_b, Tensor y);
  Operator(const Tensor a, const Tensor b, Tensor y)
      : Operator(a, b, std::nullopt, std::nullopt, std::nullopt, std::nullopt,
                 std::nullopt, y) {}
  ~Operator() override;
  void operator()(const Tensor a, const Tensor b, const std::optional<Tensor> c,
                  std::optional<float> alpha, std::optional<float> beta,
                  std::optional<int> trans_a, std::optional<int> trans_b,
                  Tensor y) const override;

 private:
  struct MateState;
  mutable std::unique_ptr<MateState> state_;
  mutable std::mutex mutex_;
};
}  // namespace infini::ops
#endif
