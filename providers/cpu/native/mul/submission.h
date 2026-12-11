#pragma once

#include "../common/binary_geometry.h"

namespace infini::ops::cpu {
INFINIOPS_INTERNAL void submit_mul(const void *input, const void *other, void *out, DataType dtype,
                                   std::size_t count, std::size_t rank, BinaryLayout layout);

class INFINIOPS_INTERNAL ScalarMul {
 public:
  static bool supports(const Tensor &input, const Tensor &out);
  ScalarMul(const Tensor &input, double alpha, const Tensor &out);
  void run(const Tensor &input, double alpha, const Tensor &out) const;

 private:
  const Tensor input_, out_;
  const double alpha_;
  std::size_t bytes_ = 0;
};
} // namespace infini::ops::cpu
