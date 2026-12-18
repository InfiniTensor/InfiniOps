#ifndef INFINI_OPS_ILUVATAR_CAT_KERNEL_H_
#define INFINI_OPS_ILUVATAR_CAT_KERNEL_H_

#include <cstdint>
#include <vector>

#include "base/cat.h"
#include "native/cuda/iluvatar/ops/copy/kernel.h"
#include "native/cuda/ops/cat/kernel.h"

namespace infini::ops {

template <>
class Operator<Cat, Device::Type::kIluvatar> : public CudaCat {
 public:
  using CudaCat::CudaCat;

  static bool supports(const std::vector<Tensor>& tensors, int64_t dim,
                       Tensor out) {
    if (out.device().type() != Device::Type::kIluvatar ||
        !Cat::supports(tensors, dim, out))
      return false;
    for (const auto& tensor : tensors)
      if (tensor.device() != out.device()) return false;
    return true;
  }

  void operator()(const std::vector<Tensor> tensors, int64_t,
                  Tensor out) const override {
    // CudaCat slices the output by stride. Cat normalizes negative axes.
    CudaCat::operator()(tensors, dim_, out);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ILUVATAR_CAT_KERNEL_H_
