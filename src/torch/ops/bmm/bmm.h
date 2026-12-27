#ifndef INFINI_OPS_TORCH_BMM_H_
#define INFINI_OPS_TORCH_BMM_H_

#include "base/bmm.h"

namespace infini::ops {

template <Device::Type kDev>
class Operator<Bmm, kDev, 16> : public Bmm {
 public:
  using Bmm::Bmm;

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const Tensor mat2,
                  Tensor out) const override;
};

}  // namespace infini::ops

#endif  // INFINI_OPS_TORCH_BMM_H_
