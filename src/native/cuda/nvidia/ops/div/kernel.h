#ifndef INFINI_OPS_NVIDIA_DIV_KERNEL_H_
#define INFINI_OPS_NVIDIA_DIV_KERNEL_H_

#include <cuda_runtime_api.h>

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <string>

#include "base/div.h"
#include "native/cuda/nvidia/ops/binary_view_capture.h"
#include "native/cuda/nvidia/runtime_.h"

namespace infini::ops::nvidia_div_detail {

struct Layout {
  std::int64_t ndim = 0;
  std::int64_t shape[16]{};
  std::int64_t input_strides[16]{};
  std::int64_t out_strides[16]{};
  bool contiguous = false;
};

void LaunchScalarDiv(const void* input, void* out, DataType dtype, double other,
                     const Layout* layout, std::size_t count,
                     cudaStream_t stream);

}  // namespace infini::ops::nvidia_div_detail

namespace infini::ops {

template <>
class Operator<Div, Device::Type::kNvidia, 0> : public Div {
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
    using namespace nvidia_binary_view;
    const auto ndim = input.shape().size();
    if (input.device().type() != Device::Type::kNvidia ||
        input.device() != out.device() || input.dtype() != out.dtype() ||
        (input.dtype() != DataType::kFloat16 &&
         input.dtype() != DataType::kBFloat16 &&
         input.dtype() != DataType::kFloat32 &&
         input.dtype() != DataType::kFloat64) ||
        ndim > 16 || out.shape() != input.shape() ||
        input.strides().size() != ndim || out.strides().size() != ndim ||
        !NonOverlappingOutput(out)) {
      return false;
    }
    std::size_t count = 1;
    constexpr auto max_offset =
        static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max());
    for (std::size_t d = 0; d < ndim; ++d) {
      const auto extent = input.shape()[d];
      if (extent > max_offset || input.strides()[d] < 0 ||
          out.strides()[d] < 0 ||
          static_cast<std::size_t>(input.strides()[d]) > max_offset ||
          static_cast<std::size_t>(out.strides()[d]) > max_offset ||
          (extent && count > max_offset / extent)) {
        return false;
      }
      count *= extent;
    }
    std::size_t input_bytes = 0, out_bytes = 0;
    if (!SpanBytes(input, &input_bytes) || !SpanBytes(out, &out_bytes) ||
        input_bytes > max_offset || out_bytes > max_offset) {
      return false;
    }
    const bool exact_inplace = input.data() == out.data() &&
                               input.shape() == out.shape() &&
                               input.strides() == out.strides();
    return !Overlaps(input, input_bytes, out, out_bytes) || exact_inplace;
  }

  Operator(const Tensor input, const Tensor other, Tensor out)
      : Div(input, other, out) {
    std::fprintf(
        stderr, "%s:%d (%s): NVIDIA native `Div` only supports scalar `Div`.\n",
        __FILE__, __LINE__, __func__);
    assert(false && "NVIDIA native `Div` only supports scalar `Div`");
    std::abort();
  }
  Operator(const Tensor input, const Tensor other,
           const std::optional<std::string> rounding_mode, Tensor out)
      : Div(input, other, rounding_mode, out) {
    std::fprintf(
        stderr, "%s:%d (%s): NVIDIA native `Div` only supports scalar `Div`.\n",
        __FILE__, __LINE__, __func__);
    assert(false && "NVIDIA native `Div` only supports scalar `Div`");
    std::abort();
  }
  Operator(const Tensor input, const double other,
           const std::optional<std::string> rounding_mode, Tensor out)
      : Div(input, other, rounding_mode, out) {
    std::fprintf(
        stderr,
        "%s:%d (%s): NVIDIA native `Div` only supports plain scalar `Div`.\n",
        __FILE__, __LINE__, __func__);
    assert(false && "NVIDIA native `Div` only supports plain scalar `Div`");
    std::abort();
  }

  Operator(const Tensor input, const double other, Tensor out)
      : Div(input, other, out), count_(out.numel()) {
    if (!supports(input, other, out)) {
      std::fprintf(stderr,
                   "%s:%d (%s): Unsupported NVIDIA scalar `Div` layout.\n",
                   __FILE__, __LINE__, __func__);
      assert(false && "Unsupported NVIDIA scalar `Div` layout");
      std::abort();
    }
    layout_.ndim = static_cast<std::int64_t>(input.ndim());
    layout_.contiguous = input.IsContiguous() && out.IsContiguous();
    for (std::size_t d = 0; d < input.ndim(); ++d) {
      layout_.shape[d] = static_cast<std::int64_t>(input.shape()[d]);
      layout_.input_strides[d] = static_cast<std::int64_t>(input.strides()[d]);
      layout_.out_strides[d] = static_cast<std::int64_t>(out.strides()[d]);
    }
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor, const Tensor, Tensor) const override {
    std::fprintf(
        stderr, "%s:%d (%s): NVIDIA native `Div` only supports scalar `Div`.\n",
        __FILE__, __LINE__, __func__);
    assert(false && "NVIDIA native `Div` only supports scalar `Div`");
    std::abort();
  }
  void operator()(const Tensor, const Tensor, const std::optional<std::string>,
                  Tensor) const override {
    std::fprintf(
        stderr, "%s:%d (%s): NVIDIA native `Div` only supports scalar `Div`.\n",
        __FILE__, __LINE__, __func__);
    assert(false && "NVIDIA native `Div` only supports scalar `Div`");
    std::abort();
  }
  void operator()(const Tensor, const double, const std::optional<std::string>,
                  Tensor) const override {
    std::fprintf(
        stderr,
        "%s:%d (%s): NVIDIA native `Div` only supports plain scalar `Div`.\n",
        __FILE__, __LINE__, __func__);
    assert(false && "NVIDIA native `Div` only supports plain scalar `Div`");
    std::abort();
  }

  void operator()(const Tensor input, const double other,
                  Tensor out) const override {
    if (count_ == 0) return;
    auto cuda_stream = static_cast<cudaStream_t>(stream_ ? stream_ : nullptr);
    nvidia_div_detail::LaunchScalarDiv(
        input.data(), out.data(), out.dtype(), other,
        layout_.contiguous ? nullptr : &layout_, count_, cuda_stream);
  }

 private:
  std::size_t count_{0};
  nvidia_div_detail::Layout layout_{};
};

}  // namespace infini::ops

#endif
