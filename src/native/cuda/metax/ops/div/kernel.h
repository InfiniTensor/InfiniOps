#ifndef INFINI_OPS_METAX_DIV_KERNEL_H_
#define INFINI_OPS_METAX_DIV_KERNEL_H_

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include "base/div.h"
#include "native/cuda/metax/runtime_.h"

namespace infini::ops::metax_div_detail {

struct Layout {
  std::int64_t ndim = 0;
  std::int64_t shape[16]{};
  std::int64_t input_strides[16]{};
  std::int64_t out_strides[16]{};
  bool contiguous = false;
};

void LaunchScalarDiv(const void* input, void* out, DataType dtype, double other,
                     const Layout* layout, std::size_t count,
                     mcStream_t stream);

}  // namespace infini::ops::metax_div_detail

namespace infini::ops {

template <>
class Operator<Div, Device::Type::kMetax, 0> : public Div {
 public:
  static bool supports(const Tensor, const Tensor, Tensor) { return false; }
  static bool supports(const Tensor, const Tensor,
                       const std::optional<std::string>, Tensor) {
    return false;
  }
  static bool supports(Tensor, const Tensor) { return false; }
  static bool supports(Tensor, const Tensor, const std::optional<std::string>) {
    return false;
  }
  static bool supports(const Tensor, const double,
                       const std::optional<std::string>, Tensor) {
    return false;
  }

  static bool supports(const Tensor input, const double, Tensor out) {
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

  Operator(const Tensor input, const Tensor other, Tensor out)
      : Div(input, other, out) {
    assert(false && "MetaX native Div only supports scalar Div");
  }
  Operator(const Tensor input, const Tensor other,
           const std::optional<std::string> rounding_mode, Tensor out)
      : Div(input, other, rounding_mode, out) {
    assert(false && "MetaX native Div only supports scalar Div");
  }
  Operator(const Tensor input, const double other,
           const std::optional<std::string> rounding_mode, Tensor out)
      : Div(input, other, rounding_mode, out) {
    assert(false && "MetaX native Div does not support rounding_mode");
  }
  Operator(const Tensor input, const double other, Tensor out)
      : Div(input, other, out), count_(out.numel()) {
    assert(supports(input, other, out) &&
           "Unsupported MetaX scalar Div layout");
    layout_.ndim = static_cast<std::int64_t>(input.ndim());
    layout_.contiguous = input.IsContiguous() && out.IsContiguous();
    for (std::size_t d = 0; d < input.ndim(); ++d) {
      layout_.shape[d] = static_cast<std::int64_t>(input.shape()[d]);
      layout_.input_strides[d] = static_cast<std::int64_t>(input.strides()[d]);
      layout_.out_strides[d] = static_cast<std::int64_t>(out.strides()[d]);
    }
  }

  bool capture_safe() const override { return true; }

  using Div::operator();

  void operator()(const Tensor, const Tensor, Tensor) const override {
    assert(false && "MetaX native Div only supports scalar Div");
  }
  void operator()(const Tensor, const Tensor, const std::optional<std::string>,
                  Tensor) const override {
    assert(false && "MetaX native Div only supports scalar Div");
  }
  void operator()(const Tensor, const double, const std::optional<std::string>,
                  Tensor) const override {
    assert(false && "MetaX native Div does not support rounding_mode");
  }
  void operator()(const Tensor input, const double other,
                  Tensor out) const override {
    if (count_ == 0) return;
    auto mc_stream = static_cast<mcStream_t>(stream_ ? stream_ : nullptr);
    metax_div_detail::LaunchScalarDiv(
        input.data(), out.data(), out.dtype(), other,
        layout_.contiguous ? nullptr : &layout_, count_, mc_stream);
  }

 private:
  std::size_t count_{0};
  metax_div_detail::Layout layout_{};
};

}  // namespace infini::ops

#endif
