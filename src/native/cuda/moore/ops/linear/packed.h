#ifndef INFINI_OPS_MOORE_LINEAR_PACKED_H_
#define INFINI_OPS_MOORE_LINEAR_PACKED_H_

#include "base/linear.h"

namespace infini::ops {
template <>
class Operator<Linear, Device::Type::kMoore, 1> : public Linear {
 public:
  using Linear::Linear;
  static bool supports(const Config& config, Tensor input, Tensor weight,
                       std::optional<Tensor> bias, Tensor out);
  bool capture_safe() const override { return true; }
  void operator()(Tensor input, Tensor weight, std::optional<Tensor> bias,
                  Tensor out) const override;
};

}  // namespace infini::ops
#endif
