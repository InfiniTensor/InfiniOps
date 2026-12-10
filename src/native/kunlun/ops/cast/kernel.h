#ifndef INFINI_OPS_KUNLUN_CAST_KERNEL_H_
#define INFINI_OPS_KUNLUN_CAST_KERNEL_H_

#include <cassert>
#include <stdexcept>

#include "base/cast.h"
#include "native/kunlun/elementwise_common.h"
#include "native/kunlun/launch2_declarations.h"
#include "native/kunlun/runtime_.h"

namespace infini::ops {

// Kunlun cast between f32/f16/bf16 (any direction). Flat, contiguous.
template <>
class Operator<Cast, Device::Type::kKunlun> : public Cast {
 public:
  using Cast::Cast;

  bool capture_safe() const override { return true; }

  // Flat contiguous f32/f16/bf16 in either direction; the dispatcher
  // rejects unsupported metadata before the operator is constructed.
  static bool supports(const Tensor input, Tensor out) {
    switch (input.dtype()) {
      case DataType::kFloat32:
      case DataType::kFloat16:
      case DataType::kBFloat16:
        break;
      default:
        return false;
    }
    switch (out.dtype()) {
      case DataType::kFloat32:
      case DataType::kFloat16:
      case DataType::kBFloat16:
        break;
      default:
        return false;
    }
    return input.IsContiguous() && out.IsContiguous();
  }

  void operator()(const Tensor input, Tensor out) const override {
    if (output_size_ == 0) {
      return;
    }
    // Guaranteed by supports(); re-checked for a direct caller.
    assert(is_input_contiguous_ && is_out_contiguous_ &&
           "kunlun cast: requires contiguous tensors");
    assert((input_dtype_ == DataType::kFloat32 ||
            input_dtype_ == DataType::kFloat16 ||
            input_dtype_ == DataType::kBFloat16) &&
           "kunlun cast: unsupported input dtype");
    assert((out_dtype_ == DataType::kFloat32 ||
            out_dtype_ == DataType::kFloat16 ||
            out_dtype_ == DataType::kBFloat16) &&
           "kunlun cast: unsupported output dtype");
    auto* stream = static_cast<XPUStream>(stream_ ? stream_ : nullptr);
    const int tag_in = detail::KunlunDtypeTag(input_dtype_);
    const int tag_out = detail::KunlunDtypeTag(out_dtype_);
    kunlun_launch::LaunchCast(tag_in, tag_out, out.data(), input.data(),
                              (unsigned long long)output_size_, stream);
  }
};

}  // namespace infini::ops

#endif
