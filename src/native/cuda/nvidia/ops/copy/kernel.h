#ifndef INFINI_OPS_NVIDIA_COPY_KERNEL_H_
#define INFINI_OPS_NVIDIA_COPY_KERNEL_H_

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <utility>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/copy/kernel.h"

namespace infini::ops::nvidia_copy_detail {
struct InnerRowLayout {
  int ndim = 0;
  int64_t shape[8]{};
  int64_t in_row_strides_u4[8]{};
  int64_t out_row_strides_u4[8]{};
};
void LaunchCopyContiguousU4(const void* src, void* dst, std::size_t total_bytes,
                            cudaStream_t stream);
void LaunchCopyInnerRowU4(const void* src, void* dst,
                          const InnerRowLayout& layout, std::size_t total_rows,
                          std::size_t row_bytes, cudaStream_t stream);
}  // namespace infini::ops::nvidia_copy_detail

namespace infini::ops {

template <>
class Operator<Copy, Device::Type::kNvidia>
    : public CudaCopy<Runtime<Device::Type::kNvidia>> {
 public:
  using Base = CudaCopy<Runtime<Device::Type::kNvidia>>;
  using Base::Base;
  // All dispatched types use kernels and constructor-owned metadata on replay.
  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, const bool non_blocking,
                  Tensor out) const override {
    if (output_size_ == 0 || SameView(input, out)) return;
    if (input.dtype() == out.dtype()) {
      const std::size_t elem_bytes = out.element_size();
      auto cuda_stream = static_cast<cudaStream_t>(stream_ ? stream_ : nullptr);
      if (is_input_contiguous_ && is_out_contiguous_ &&
          input_shape_ == out_shape_) {
        const std::size_t total_bytes = output_size_ * elem_bytes;
        if ((total_bytes % 16 == 0) &&
            (reinterpret_cast<std::uintptr_t>(input.data()) % 16 == 0) &&
            (reinterpret_cast<std::uintptr_t>(out.data()) % 16 == 0)) {
          nvidia_copy_detail::LaunchCopyContiguousU4(input.data(), out.data(),
                                                     total_bytes, cuda_stream);
          return;
        }
      } else if (ndim_ >= 2 && ndim_ <= 9 && input_shape_ == out_shape_ &&
                 input_strides_.back() == 1 && out_strides_.back() == 1) {
        const std::size_t row_bytes = out_shape_.back() * elem_bytes;
        if ((row_bytes % 16 == 0) &&
            (reinterpret_cast<std::uintptr_t>(input.data()) % 16 == 0) &&
            (reinterpret_cast<std::uintptr_t>(out.data()) % 16 == 0)) {
          bool strides_ok = true;
          nvidia_copy_detail::InnerRowLayout layout{};
          layout.ndim = static_cast<int>(ndim_ - 1);
          std::size_t total_rows = 1;
          for (std::size_t d = 0; d + 1 < ndim_; ++d) {
            const int64_t in_bytes = static_cast<int64_t>(input_strides_[d]) *
                                     static_cast<int64_t>(elem_bytes);
            const int64_t out_bytes = static_cast<int64_t>(out_strides_[d]) *
                                      static_cast<int64_t>(elem_bytes);
            if (in_bytes < 0 || out_bytes < 0 || (in_bytes % 16 != 0) ||
                (out_bytes % 16 != 0)) {
              strides_ok = false;
              break;
            }
            layout.shape[d] = static_cast<int64_t>(out_shape_[d]);
            layout.in_row_strides_u4[d] = in_bytes >> 4;
            layout.out_row_strides_u4[d] = out_bytes >> 4;
            total_rows *= out_shape_[d];
          }
          if (strides_ok && total_rows <= 2147483647ULL) {
            nvidia_copy_detail::LaunchCopyInnerRowU4(input.data(), out.data(),
                                                     layout, total_rows,
                                                     row_bytes, cuda_stream);
            return;
          }
        }
      }
    }
    Base::operator()(input, non_blocking, out);
  }
};

}  // namespace infini::ops

#endif
