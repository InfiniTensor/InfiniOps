#pragma once
#include <cstdio>
#include <stdexcept>

#include "base/per_channel_quant_i8.h"
#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/nvidia/ops/binary_view_capture.h"
namespace infini::ops::nvidia_per_channel_i8_detail {
void Launch(const void*, std::int8_t*, float*, DataType, std::size_t,
            std::size_t, cudaStream_t);
}
namespace infini::ops {
template <>
class Operator<PerChannelQuantI8, Device::Type::kIluvatar, 0>
    : public PerChannelQuantI8 {
 public:
  static bool supports(const Tensor x, Tensor packed, Tensor scale) {
    using namespace nvidia_binary_view;
    const auto fail = [&](const char* reason) {
      std::fprintf(stderr,
                   "DSV4_PER_CHANNEL reject=%s "
                   "x={ndim=%zu,m=%zu,n=%zu,dtype=%d,contig=%d} "
                   "packed={ndim=%zu,m=%zu,n=%zu,dtype=%d,contig=%d} "
                   "scale={ndim=%zu,m=%zu,n=%zu,dtype=%d,contig=%d}\n",
                   reason, x.ndim(), x.shape()[0], x.shape()[1],
                   static_cast<int>(x.dtype()), x.IsContiguous(), packed.ndim(),
                   packed.shape()[0], packed.shape()[1],
                   static_cast<int>(packed.dtype()), packed.IsContiguous(),
                   scale.ndim(), scale.shape()[0],
                   scale.shape().size() > 1 ? scale.shape()[1] : 0,
                   static_cast<int>(scale.dtype()), scale.IsContiguous());
      return false;
    };
    if (x.device().type() != Device::Type::kIluvatar ||
        x.device() != packed.device() || x.device() != scale.device() ||
        x.ndim() != 2 || x.shape() != packed.shape() || !x.IsContiguous() ||
        !packed.IsContiguous() || !scale.IsContiguous() ||
        scale.shape() != Tensor::Shape{x.shape()[0], 1} ||
        packed.dtype() != DataType::kInt8 ||
        scale.dtype() != DataType::kFloat32 ||
        (x.dtype() != DataType::kFloat16 && x.dtype() != DataType::kBFloat16 &&
         x.dtype() != DataType::kFloat32) ||
        !x.shape()[1])
      return fail("layout");
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess || device != x.device().index())
      return fail("active-device");
    std::size_t xb = 0, pb = 0, sb = 0;
    if (!SpanBytes(x, &xb) || !SpanBytes(packed, &pb) || !SpanBytes(scale, &sb))
      return fail("span");
    if ((xb && reinterpret_cast<std::uintptr_t>(x.data()) % x.element_size()) ||
        (sb && reinterpret_cast<std::uintptr_t>(scale.data()) % sizeof(float)))
      return fail("alignment");
    if (Overlaps(x, xb, packed, pb) || Overlaps(x, xb, scale, sb) ||
        Overlaps(packed, pb, scale, sb))
      return fail("overlap");
    return true;
  }
  Operator(const Tensor x, Tensor packed, Tensor scale)
      : PerChannelQuantI8(x, packed, scale) {}
  bool capture_safe() const override { return true; }
  void operator()(const Tensor x, Tensor packed, Tensor scale) const override {
    if (!supports(x, packed, scale))
      throw std::invalid_argument("unsupported per-channel INT8 operands");
    nvidia_per_channel_i8_detail::Launch(
        x.data(), static_cast<std::int8_t*>(packed.data()),
        static_cast<float*>(scale.data()), x.dtype(), x.shape()[0],
        x.shape()[1], static_cast<cudaStream_t>(stream_ ? stream_ : 0));
  }
};
}  // namespace infini::ops
