#ifndef INFINI_OPS_KUNLUN_FILL_KERNEL_H_
#define INFINI_OPS_KUNLUN_FILL_KERNEL_H_

#include <cassert>
#include <stdexcept>

#include "base/fill.h"
#include "native/kunlun/elementwise_common.h"
#include "native/kunlun/launch2_declarations.h"
#include "native/kunlun/runtime_.h"

namespace infini::ops {

// Kunlun fill: broadcast-aware scalar fill (f32/f16/bf16; f64 and the
// tensor-value overload are unsupported — InfiniLM only uses the scalar).
template <>
class Operator<Fill, Device::Type::kKunlun> : public Fill {
 public:
  using Fill::Fill;

  bool capture_safe() const override { return true; }

  // Kunlun covers the scalar fill for f32/f16/bf16 up to rank 8; the
  // base supports() handles shape/dtype/device agreement.
  static bool supports(const Tensor& input, double value, const Tensor& out) {
    if (!Fill::supports(input, value, out)) {
      return false;
    }
    (void)value;
    if (out.dtype() == DataType::kFloat64) {
      return false;
    }
    return out.ndim() <= 8;
  }

  void operator()(const Tensor input, const double value,
                  Tensor out) const override {
    (void)input;
    if (out.numel() == 0) {
      return;
    }
    if (out.ndim() > 8) {
      throw std::runtime_error("kunlun fill: rank exceeds 8");
    }
    if (!valid_output(out, false)) {
      throw std::runtime_error("kunlun fill: invalid output layout");
    }
    auto* stream = static_cast<XPUStream>(stream_ ? stream_ : nullptr);
    long long shape[8];
    long long out_strides[8];
    for (std::size_t i = 0; i < out.ndim(); ++i) {
      shape[i] = (long long)out_shape_[i];
      out_strides[i] = (long long)out_strides_[i];
    }
    if (out_type_ == DataType::kFloat32) {
      const float v = static_cast<float>(value);
      kunlun_launch::LaunchFill(4, 0, out.data(), (int)out.ndim(), shape,
                                out_strides, (unsigned long long)out.numel(), v,
                                stream);
    } else if (out_type_ == DataType::kFloat64) {
      throw std::runtime_error("kunlun fill: f64 unsupported");
    } else {
      const int tag = detail::KunlunDtypeTag(out_type_);
      const float v = static_cast<float>(value);
      // i32/i64 fill through 4/8-byte lanes; f16/bf16/i16 through 2-byte.
      const int es = (tag == 4) ? 8 : (tag == 3 ? 4 : 2);
      kunlun_launch::LaunchFill(es, tag, out.data(), (int)out.ndim(), shape,
                                out_strides, (unsigned long long)out.numel(), v,
                                stream);
    }
  }

  // The base dispatch only routes scalar-value fills to the Kunlun
  // provider; declaring the tensor overload unsupported up front keeps
  // strict dispatch from constructing an operator that would assert.
  static bool supports(const Tensor& input, const Tensor& value,
                       const Tensor& out) {
    (void)input;
    (void)value;
    (void)out;
    return false;
  }

  void operator()(const Tensor input, const Tensor value,
                  Tensor out) const override {
    (void)input;
    (void)value;
    (void)out;
    // Same contract as the CUDA provider: the base dispatch never routes
    // tensor-value fills here (the scalar overload is the supported form).
    assert(false &&
           "The Kunlun `Fill` provider does not support Tensor values.");
  }
};

}  // namespace infini::ops

#endif
