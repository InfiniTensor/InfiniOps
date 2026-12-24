#ifndef INFINI_OPS_TORCH_INTERNAL_STACK_H_
#define INFINI_OPS_TORCH_INTERNAL_STACK_H_

#include "base/internal_stack.h"

namespace infini::ops {

template <Device::Type kDev>
class Operator<internal::Stack, kDev, 8> : public internal::Stack {
 public:
  using internal::Stack::Stack;

  void operator()(const std::vector<Tensor> tensors, const int64_t dim,
                  Tensor out) const override;
};

}  // namespace infini::ops

#endif
