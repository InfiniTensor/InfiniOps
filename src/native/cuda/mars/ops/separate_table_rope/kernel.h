#ifndef INFINI_OPS_MARS_SEPARATE_TABLE_ROPE_KERNEL_H_
#define INFINI_OPS_MARS_SEPARATE_TABLE_ROPE_KERNEL_H_
#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/separate_table_rope/kernel.h"
namespace infini::ops {
template <>
class Operator<SeparateTableRope, Device::Type::kMars>
    : public CudaSeparateTableRope<Runtime<Device::Type::kMars>> {
 public:
  using CudaSeparateTableRope<
      Runtime<Device::Type::kMars>>::CudaSeparateTableRope;
  static bool supports(const Tensor x, const Tensor p, const Tensor s,
                       const Tensor c, bool neox, const Tensor y) {
    return x.device().type() == Device::Type::kMars &&
           x.dtype() != DataType::kFloat64 && p.dtype() == DataType::kInt64 &&
           SeparateTableRope::supports(x, p, s, c, neox, y) &&
           separate_rope_nvidia::layout_supported(x, p, s, c, neox, y);
  }

  void operator()(const Tensor x, const Tensor p, const Tensor s,
                  const Tensor c, bool neox, Tensor y) const override {
    CudaSeparateTableRope<Runtime<Device::Type::kMars>>::operator()(
        x, p, s, c, neox, y);
    if (x.numel() == 0) return;
    const auto status = hcGetLastError();
    if (status != hcSuccess)
      throw std::runtime_error(hcGetErrorString(status));
  }
};
}  // namespace infini::ops
#endif
