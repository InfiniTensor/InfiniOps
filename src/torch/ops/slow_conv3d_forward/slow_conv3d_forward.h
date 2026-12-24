#ifndef INFINI_OPS_TORCH_SLOW_CONV3D_FORWARD_H_
#define INFINI_OPS_TORCH_SLOW_CONV3D_FORWARD_H_

#include "base/slow_conv3d_forward.h"

namespace infini::ops {

template <Device::Type kDev>
class Operator<SlowConv3dForward, kDev, 8> : public SlowConv3dForward {
 public:
  using SlowConv3dForward::SlowConv3dForward;

  void operator()(const Tensor input, const Tensor weight,
                  const std::optional<Tensor> bias,
                  const std::vector<int64_t> kernel_size,
                  const std::vector<int64_t> stride,
                  const std::vector<int64_t> padding,
                  Tensor output) const override;
};

}  // namespace infini::ops

#endif
