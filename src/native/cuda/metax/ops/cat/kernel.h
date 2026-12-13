#ifndef INFINI_OPS_METAX_CAT_KERNEL_H_
#define INFINI_OPS_METAX_CAT_KERNEL_H_

#include <cstdint>
#include <vector>

#include "base/cat.h"
#include "native/cuda/metax/ops/copy/kernel.h"
#include "native/cuda/ops/cat/kernel.h"

namespace infini::ops {

template <>
class Operator<Cat, Device::Type::kMetax, 0> : public CudaCat {
 public:
  using CudaCat::CudaCat;

  static bool supports(const std::vector<Tensor>& tensors, int64_t dim,
                       Tensor out) {
    if (out.device().type() != Device::Type::kMetax ||
        !Cat::supports(tensors, dim, out))
      return false;
    return true;
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_METAX_CAT_KERNEL_H_
