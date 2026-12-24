#pragma once

#include "aclnnop/aclnn_mm.h"
#include "base/mm.h"
#include "native/ascend/elementwise_aclnn_.h"

namespace infini::ops {

template <>
class Operator<Mm, Device::Type::kAscend> : public Mm {
 public:
  using Mm::Mm;

  bool capture_safe() const override { return false; }

  void operator()(const Tensor input, const Tensor mat2,
                  Tensor out) const override {
    if (input.ndim() != 2 || mat2.ndim() != 2 || out.ndim() != 2 ||
        input.size(1) != mat2.size(0) || input.size(0) != out.size(0) ||
        mat2.size(1) != out.size(1) || input.dtype() != mat2.dtype() ||
        out.dtype() != input.dtype() || input.device() != mat2.device() ||
        out.device() != input.device())
      throw std::invalid_argument("mm: incompatible tensors");
    if (!out.numel()) return;
    using namespace ascend::elementwise;
    Run(static_cast<aclrtStream>(stream_), "aclnnMm", aclnnMmGetWorkspaceSize,
        aclnnMm, View(input), View(mat2), View(out), int8_t{0});
  }
};

}  // namespace infini::ops
