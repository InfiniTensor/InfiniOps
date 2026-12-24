#ifndef INFINI_OPS_MARS_COPY_KERNEL_H_
#define INFINI_OPS_MARS_COPY_KERNEL_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "base/copy.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/copy/kernel.h"

namespace infini::ops::mars_copy_detail {

constexpr int kMaxDims = 8;

struct CopyLayout {
  int ndim = 0;
  std::size_t out_shape[kMaxDims]{};
  std::size_t in_shape[kMaxDims]{};
  std::ptrdiff_t out_strides[kMaxDims]{};
  std::ptrdiff_t in_strides[kMaxDims]{};
  bool out_contiguous = false;
  bool in_contiguous = false;
};

__global__ void CopyContiguousVec16Kernel(uint4* __restrict__ out,
                                          const uint4* __restrict__ in,
                                          std::size_t vec_count) {
  const std::size_t start =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t i = start; i < vec_count; i += step) {
    out[i] = in[i];
  }
}

template <typename T>
__global__ void CopyByValueStridedKernel(T* __restrict__ out,
                                         const T* __restrict__ in,
                                         std::size_t count, CopyLayout layout) {
  const std::size_t start =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t idx = start; idx < count; idx += step) {
    std::size_t out_off = idx;
    if (!layout.out_contiguous) {
      std::size_t rem = idx;
      std::ptrdiff_t off = 0;
      for (int d = layout.ndim - 1; d >= 0; --d) {
        const std::size_t dim = layout.out_shape[d];
        const std::size_t coord = rem % dim;
        rem /= dim;
        off += static_cast<std::ptrdiff_t>(coord) * layout.out_strides[d];
      }
      out_off = static_cast<std::size_t>(off);
    }
    std::size_t in_off = idx;
    if (!layout.in_contiguous) {
      std::size_t rem = idx;
      std::ptrdiff_t off = 0;
      for (int d = layout.ndim - 1; d >= 0; --d) {
        const std::size_t dim = layout.in_shape[d];
        const std::size_t coord = rem % dim;
        rem /= dim;
        off += static_cast<std::ptrdiff_t>(coord) * layout.in_strides[d];
      }
      in_off = static_cast<std::size_t>(off);
    }
    out[out_off] = in[in_off];
  }
}

}  // namespace infini::ops::mars_copy_detail

namespace infini::ops {

// Zero-allocation by-value Copy provider for Mars: avoids `cudaMalloc` +
// synchronous `cudaMemcpy(H2D)` + `cudaFree` metadata stalls on non-contiguous
// permute->contiguous() views (critical for Gemma 4 Vision & Audio encoders)
// and uses 128-bit uint4 loads/stores for aligned contiguous copies.
template <>
class Operator<Copy, Device::Type::kMars> : public Copy {
 public:
  bool capture_safe() const override { return true; }

  Operator(const Tensor input, const bool non_blocking, Tensor out)
      : Copy{input, non_blocking, out},
        use_by_value_(ndim_ <= mars_copy_detail::kMaxDims) {
    if (use_by_value_) {
      layout_.ndim = static_cast<int>(ndim_);
      layout_.out_contiguous = is_out_contiguous_;
      layout_.in_contiguous = is_input_contiguous_;
      for (std::size_t d = 0; d < ndim_; ++d) {
        layout_.out_shape[d] = out_shape_[d];
        layout_.in_shape[d] = input_shape_[d];
        layout_.out_strides[d] = out_strides_[d];
        layout_.in_strides[d] = input_strides_[d];
      }
    } else {
      fallback_ = std::make_unique<CudaCopy<Runtime<Device::Type::kMars>>>(
          input, non_blocking, out);
    }
  }

  void operator()(const Tensor input, const bool non_blocking,
                  Tensor out) const override {
    if (output_size_ == 0 || SameView(input, out)) return;
    if (!use_by_value_) {
      (*fallback_)(input, non_blocking, out);
      return;
    }
    auto stream = static_cast<Runtime<Device::Type::kMars>::Stream>(
        stream_ ? stream_ : nullptr);
    constexpr unsigned kThreads = 256;
    if (is_input_contiguous_ && is_out_contiguous_) {
      const std::size_t total_bytes =
          output_size_ * kDataTypeToSize.at(out_type_);
      if (((total_bytes & 15u) == 0u) &&
          ((reinterpret_cast<std::uintptr_t>(input.data()) & 15u) == 0u) &&
          ((reinterpret_cast<std::uintptr_t>(out.data()) & 15u) == 0u)) {
        const std::size_t vc = total_bytes >> 4;
        const auto blocks = static_cast<unsigned>(
            std::min<std::size_t>((vc + kThreads - 1) / kThreads, 65535));
        mars_copy_detail::
            CopyContiguousVec16Kernel<<<blocks, kThreads, 0, stream>>>(
                reinterpret_cast<uint4*>(out.data()),
                reinterpret_cast<const uint4*>(input.data()), vc);
        return;
      }
    }
    const auto blocks = static_cast<unsigned>(
        std::min<std::size_t>((output_size_ + kThreads - 1) / kThreads, 65535));
    DispatchFunc<AllTypes>(
        {static_cast<int64_t>(out_type_)},
        [&](auto list_tag) {
          using T = TypeMapType<Device::Type::kMars, ListGet<0>(list_tag)>;
          mars_copy_detail::CopyByValueStridedKernel<T>
              <<<blocks, kThreads, 0, stream>>>(
                  reinterpret_cast<T*>(out.data()),
                  reinterpret_cast<const T*>(input.data()), output_size_,
                  layout_);
        },
        "MarsCopyByValue");
  }

 private:
  bool use_by_value_{false};
  mars_copy_detail::CopyLayout layout_{};
  std::unique_ptr<CudaCopy<Runtime<Device::Type::kMars>>> fallback_;
};

}  // namespace infini::ops

#endif
