#ifndef INFINI_OPS_TORCH_NARROW_COPY_H_
#define INFINI_OPS_TORCH_NARROW_COPY_H_

#include "base/narrow_copy.h"

namespace infini::ops {

template <Device::Type kDev>
class Operator<NarrowCopy, kDev, 8> : public NarrowCopy {
 public:
  using NarrowCopy::NarrowCopy;

  void operator()(const Tensor input, const int64_t dim, const int64_t start,
                  const int64_t length, Tensor out) const override;
};

}  // namespace infini::ops

#endif
