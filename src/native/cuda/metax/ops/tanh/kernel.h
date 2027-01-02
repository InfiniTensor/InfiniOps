#ifndef INFINI_OPS_METAX_TANH_KERNEL_H_
#define INFINI_OPS_METAX_TANH_KERNEL_H_

#include <cassert>
#include <cstddef>
#include <cstdint>

#include "base/tanh.h"
#include "native/cuda/metax/runtime_.h"

namespace infini::ops::metax_tanh_detail {

struct Layout {
  std::int64_t ndim = 0;
  std::int64_t shape[16]{};
  std::int64_t input_strides[16]{};
  std::int64_t out_strides[16]{};
  bool contiguous = false;
};

void LaunchTanh(const void* input, void* out, DataType dtype,
                const Layout* layout, std::size_t count, mcStream_t stream);

}  // namespace infini::ops::metax_tanh_detail

namespace infini::ops {

template <>
class Operator<Tanh, Device::Type::kMetax, 0> : public Tanh {
 public:
  static bool supports(const Tensor input, Tensor out) {
    const auto ndim = input.shape().size();
    if (input.device().type() != Device::Type::kMetax ||
        input.device() != out.device() || input.dtype() != out.dtype() ||
        (input.dtype() != DataType::kFloat16 &&
         input.dtype() != DataType::kBFloat16 &&
         input.dtype() != DataType::kFloat32 &&
         input.dtype() != DataType::kFloat64) ||
        ndim > 16 || out.shape() != input.shape() ||
        input.strides().size() != ndim || out.strides().size() != ndim ||
        !out.IsContiguous()) {
      return false;
    }
    const bool exact_inplace = input.data() == out.data() &&
                               input.shape() == out.shape() &&
                               input.strides() == out.strides();
    return input.data() != out.data() || exact_inplace;
  }

  Operator(const Tensor input, Tensor out)
      : Tanh(input, out), count_(out.numel()) {
    assert(supports(input, out) && "Unsupported MetaX Tanh layout");
    layout_.ndim = static_cast<std::int64_t>(input.ndim());
    layout_.contiguous = input.IsContiguous() && out.IsContiguous();
    for (std::size_t d = 0; d < input.ndim(); ++d) {
      layout_.shape[d] = static_cast<std::int64_t>(input.shape()[d]);
      layout_.input_strides[d] = static_cast<std::int64_t>(input.strides()[d]);
      layout_.out_strides[d] = static_cast<std::int64_t>(out.strides()[d]);
    }
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, Tensor out) const override {
    if (count_ == 0) return;
    auto mc_stream = static_cast<mcStream_t>(stream_ ? stream_ : nullptr);
    metax_tanh_detail::LaunchTanh(input.data(), out.data(), out.dtype(),
                                  layout_.contiguous ? nullptr : &layout_,
                                  count_, mc_stream);
  }

 private:
  std::size_t count_{0};
  metax_tanh_detail::Layout layout_{};
};

}  // namespace infini::ops

#endif
