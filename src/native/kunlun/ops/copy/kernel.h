#ifndef INFINI_OPS_KUNLUN_COPY_KERNEL_H_
#define INFINI_OPS_KUNLUN_COPY_KERNEL_H_

#include <cassert>
#include <cstring>
#include <stdexcept>

#include "base/copy.h"
#include "native/kunlun/launch2_declarations.h"
#include "native/kunlun/runtime_.h"

namespace infini::ops {

// Kunlun copy: broadcast-aware element copy, same dtype. A same-view
// in-place call is a no-op; contiguous pairs use a flat fast path.
template <>
class Operator<Copy, Device::Type::kKunlun> : public Copy {
 public:
  using Copy::Copy;

  bool capture_safe() const override { return true; }

  // Same-device raw element move; ranks above 8 exceed the metadata
  // capacity, and a differing source dtype would be byte-reinterpreted
  // by the copy kernels. The dispatcher rejects unsupported metadata
  // before the operator is constructed.
  static bool supports(const Tensor src, bool non_blocking, Tensor out) {
    (void)non_blocking;
    if (src.device() != out.device()) {
      return false;
    }
    if (src.dtype() != out.dtype()) {
      return false;
    }
    if (out.numel() != 0 && out.ndim() > 8) {
      return false;
    }
    const int element_size = out.element_size();
    return element_size == 2 || element_size == 4 || element_size == 8;
  }

  void operator()(const Tensor src, const bool non_blocking,
                  Tensor out) const override {
    (void)non_blocking;
    if (output_size_ == 0) {
      return;
    }
    // Guaranteed by supports(); re-checked for a direct caller.
    assert(src.device() == out.device() && src.dtype() == out.dtype() &&
           "kunlun copy: device/dtype mismatch");
    assert(out.ndim() <= 8 && "kunlun copy: rank exceeds 8");
    const int element_size_check = out.element_size();
    assert((element_size_check == 2 || element_size_check == 4 ||
            element_size_check == 8) &&
           "kunlun copy: unsupported element size");
    auto* stream = static_cast<XPUStream>(stream_ ? stream_ : nullptr);

    // The flat path copies `output_size_` linear elements from `src`; it is
    // only valid when the input has exactly as many elements (no broadcast).
    const bool flat = is_input_contiguous_ && is_out_contiguous_ &&
                      input_type_ == out_type_ && src.numel() == output_size_;
    if (flat && SameView(src, out)) {
      return;
    }

    const int element_size = out.element_size();
    if (element_size != 2 && element_size != 4 && element_size != 8) {
      throw std::runtime_error("kunlun copy: unsupported element size");
    }
    if (input_type_ != out_type_) {
      // The CopyKernel moves raw elements; it performs no conversion, so a
      // differing source dtype would reinterpret the bytes. (The flat path
      // above already requires matching dtypes.)
      throw std::runtime_error(
          "kunlun copy: cross-dtype copy is not a raw move; use Cast");
    }

    if (flat) {
      // Plain linear copy via the strided kernel with rank-1 metadata.
      const long long shape1[1] = {(long long)output_size_};
      const long long one[1] = {1};
      kunlun_launch::LaunchCopy(element_size, out.data(), src.data(), 1, shape1,
                                one, one, (unsigned long long)output_size_,
                                stream);
      return;
    }

    if (out.ndim() > 8) {
      throw std::runtime_error("kunlun copy: rank exceeds 8");
    }
    long long shape[8];
    long long in_strides[8];
    long long out_strides[8];
    for (std::size_t i = 0; i < out.ndim(); ++i) {
      shape[i] = (long long)out_shape_[i];
      in_strides[i] = (long long)input_strides_[i];
      out_strides[i] = (long long)out_strides_[i];
    }
    kunlun_launch::LaunchCopy(element_size, out.data(), src.data(),
                              (int)out.ndim(), shape, in_strides, out_strides,
                              (unsigned long long)output_size_, stream);
  }
};

}  // namespace infini::ops

#endif
