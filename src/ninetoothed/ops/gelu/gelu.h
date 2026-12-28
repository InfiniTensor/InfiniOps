#ifndef INFINI_OPS_NINETOOTHED_GELU_H_
#define INFINI_OPS_NINETOOTHED_GELU_H_

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>

#include "base/gelu.h"
#include "data_type.h"
#include "gelu/infini_ops_ninetoothed_gelu.h"
#include "ninetoothed/tensor.h"

namespace infini::ops {

template <>
class Operator<Gelu, Device::Type::kNvidia, 9> : public Gelu {
 public:
  using Gelu::Gelu;
  using Gelu::operator();

  static bool supports(const Tensor input, const std::string approximate,
                       Tensor out) {
    if (approximate != "tanh") {
      return false;
    }
    const std::size_t ndim = out.ndim();
    if (ndim < 2 || out.numel() == 0 || input.ndim() != ndim ||
        input.dtype() != out.dtype()) {
      return false;
    }
    if (ninetoothed::DataTypeIndex(out.dtype()) < 0 ||
        input.HasBroadcastDim() || out.HasBroadcastDim()) {
      return false;
    }
    for (std::size_t i = 0; i < ndim; ++i) {
      if (input.size(i) != out.size(i)) {
        return false;
      }
    }
    const auto width = out.size(ndim - 1);
    return width > 0 && IsCollapsible2DRowLayout(input, width) &&
           IsCollapsible2DRowLayout(out, width);
  }

  void operator()(const Tensor input, const std::string approximate,
                  Tensor out) const override {
    const int dtype_index = ninetoothed::DataTypeIndex(out_type_);
    if (dtype_index < 0 || approximate != "tanh") {
      std::abort();
    }

    const uint64_t width = static_cast<uint64_t>(out_shape_[ndim_ - 1]);
    uint64_t shape[2] = {static_cast<uint64_t>(output_size_ / width), width};
    int64_t in_strides[2] = {static_cast<int64_t>(input_strides_[ndim_ - 2]),
                             1};
    int64_t out_strides[2] = {static_cast<int64_t>(out_strides_[ndim_ - 2]), 1};

    ninetoothed::Tensor nt_in(const_cast<void*>(input.data()), shape,
                              in_strides);
    ninetoothed::Tensor nt_out(out.data(), shape, out_strides);

    const auto result = launch_infini_ops_ninetoothed_gelu(
        static_cast<NineToothedStream>(stream_), nt_in, nt_out, dtype_index);
    if (result != 0) {
      std::abort();
    }
  }

 private:
  static bool IsCollapsible2DRowLayout(const Tensor t,
                                       const Tensor::Size width) {
    const std::size_t ndim = t.ndim();
    if (ndim < 2 || t.stride(ndim - 1) != 1 ||
        t.stride(ndim - 2) < static_cast<Tensor::Stride>(width)) {
      return false;
    }
    for (std::size_t d = 0; d + 2 < ndim; ++d) {
      const auto expected =
          static_cast<Tensor::Stride>(t.size(d + 1)) * t.stride(d + 1);
      if (t.stride(d) != expected) {
        return false;
      }
    }
    return true;
  }
};

}  // namespace infini::ops

#endif
