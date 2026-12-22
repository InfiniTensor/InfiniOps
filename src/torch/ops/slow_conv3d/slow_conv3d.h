#ifndef INFINI_OPS_TORCH_SLOW_CONV3D_H_
#define INFINI_OPS_TORCH_SLOW_CONV3D_H_

#include "base/slow_conv3d.h"

namespace infini::ops {

template <Device::Type kDev>
class Operator<SlowConv3d, kDev, 8> : public SlowConv3d {
 public:
  using SlowConv3d::SlowConv3d;

  void operator()(const Tensor input, const Tensor weight,
                  const std::optional<Tensor> bias,
                  const std::vector<int64_t> kernel_size,
                  const std::vector<int64_t> stride,
                  const std::vector<int64_t> padding,
                  Tensor out) const override;
};

}  // namespace infini::ops

#endif
