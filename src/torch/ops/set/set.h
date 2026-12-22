#ifndef INFINI_OPS_TORCH_SET_H_
#define INFINI_OPS_TORCH_SET_H_

#include "base/set.h"

namespace infini::ops {

template <Device::Type kDev>
class Operator<Set, kDev, 8> : public Set {
 public:
  using Set::Set;

  void operator()(const Tensor input, const Tensor source,
                  const int64_t storage_offset, const std::vector<int64_t> size,
                  const std::vector<int64_t> stride, Tensor out) const override;

  void operator()(const Tensor input, const Tensor source,
                  Tensor out) const override;
};

}  // namespace infini::ops

#endif
