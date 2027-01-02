#ifndef INFINI_OPS_CUDA_COPY_KERNEL_H_
#define INFINI_OPS_CUDA_COPY_KERNEL_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "base/copy.h"
#include "common/generic_utils.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/copy/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaCopy : public Copy {
 public:
  CudaCopy(const Tensor input, const bool non_blocking, Tensor out)
      : Copy{input, non_blocking, out} {
    if (!output_size_ || (is_input_contiguous_ && is_out_contiguous_)) return;
    size_t shape_size = ndim_ * sizeof(*d_input_shape_);
    size_t strides_size = ndim_ * sizeof(*d_input_strides_);
    const size_t metadata_size = 2 * (shape_size + strides_size);
    std::vector<std::byte> metadata(metadata_size);

    auto* d_metadata_ = metadata_.Allocate(metadata_size);

    size_t offset = 0;
    d_input_shape_ = reinterpret_cast<Tensor::Size*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, input_shape_.data(), shape_size);
    offset += shape_size;

    d_out_shape_ = reinterpret_cast<Tensor::Size*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, out_shape_.data(), shape_size);
    offset += shape_size;

    d_input_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, input_strides_.data(), strides_size);
    offset += strides_size;

    d_out_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, out_strides_.data(), strides_size);

    const bool copied =
        Backend::Memcpy(d_metadata_, metadata.data(), metadata_size,
                        Backend::kMemcpyHostToDevice) == Backend::kSuccess;
    if (!copied) throw std::runtime_error("CudaCopy metadata copy failed");
  }

  void operator()(const Tensor input, const bool /*non_blocking*/,
                  Tensor out) const override {
    if (output_size_ == 0 || SameView(input, out)) return;

    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    if constexpr (Backend::kDeviceType == Device::Type::kMars ||
                  Backend::kDeviceType == Device::Type::kMetax) {
      if (is_input_contiguous_ && is_out_contiguous_) {
        const size_t total_bytes = output_size_ * input.element_size();
        if ((total_bytes % 16 == 0) &&
            (reinterpret_cast<uintptr_t>(input.data()) % 16 == 0) &&
            (reinterpret_cast<uintptr_t>(out.data()) % 16 == 0)) {
          const size_t nvec = total_bytes >> 4;
          const unsigned vblocks = static_cast<unsigned>(
              std::min<size_t>((nvec + 255) / 256, 65535));
          CopyContiguousU4Kernel<<<vblocks, 256, 0, cuda_stream>>>(
              reinterpret_cast<uint4*>(out.data()),
              reinterpret_cast<const uint4*>(input.data()), nvec);
          return;
        }
      }
    }
    if constexpr (Backend::kDeviceType == Device::Type::kMars ||
                  Backend::kDeviceType == Device::Type::kMetax) {
      // Handle 2D/3D/4D HND decode K/V slice ([H, 1, D] or [1, H, 1, D])
      // with contiguous last dim and uniform stride across non-unit rows
      // (cuts #124 copy_slice_4KB from 4.67-4.97 us -> ~2.1 us!).
      if (ndim_ >= 2 && input_strides_.back() == 1 &&
          out_strides_.back() == 1) {
        const size_t elem_bytes = input.element_size();
        const size_t row_bytes = input_shape_.back() * elem_bytes;
        if (row_bytes > 0 && (row_bytes % 16 == 0) &&
            (reinterpret_cast<uintptr_t>(input.data()) % 16 == 0) &&
            (reinterpret_cast<uintptr_t>(out.data()) % 16 == 0)) {
          size_t non_unit_dim = ndim_;
          size_t n_rows = 1;
          for (size_t d = 0; d + 1 < ndim_; ++d) {
            if (out_shape_[d] > 1) {
              if (non_unit_dim != ndim_) {
                non_unit_dim = ndim_ + 1;  // >1 non-unit outer dim
                break;
              }
              non_unit_dim = d;
              n_rows = out_shape_[d];
            }
          }
          if (non_unit_dim <= ndim_ && n_rows > 0) {
            const ptrdiff_t in_stride_bytes =
                (non_unit_dim < ndim_) ? (input_strides_[non_unit_dim] *
                                          static_cast<ptrdiff_t>(elem_bytes))
                                       : 0;
            const ptrdiff_t out_stride_bytes =
                (non_unit_dim < ndim_) ? (out_strides_[non_unit_dim] *
                                          static_cast<ptrdiff_t>(elem_bytes))
                                       : 0;
            if ((in_stride_bytes % 16 == 0) && (out_stride_bytes % 16 == 0)) {
              const size_t row_u4 = row_bytes >> 4;
              const unsigned threads = static_cast<unsigned>(
                  row_u4 <= 64 ? 64 : (row_u4 <= 128 ? 128 : 256));
              CopyRowsU4Kernel<<<static_cast<unsigned>(n_rows), threads, 0,
                                 cuda_stream>>>(
                  reinterpret_cast<uint4*>(out.data()),
                  reinterpret_cast<const uint4*>(input.data()), row_u4, n_rows,
                  out_stride_bytes >> 4, in_stride_bytes >> 4);
              return;
            }
          }
        }
      }
    }
    dim3 block(std::min(static_cast<Tensor::Size>(block_size_), output_size_));
    dim3 grid(utils::CeilDiv(output_size_, block.x));

    DispatchFunc<AllTypes, List<128, 256, 512, 1024>>(
        {static_cast<int64_t>(out_type_), block_size_},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr int kBlockSize = ListGet<1>(list_tag);

          CopyKernel<T, kBlockSize><<<grid, block, 0, cuda_stream>>>(
              reinterpret_cast<T*>(out.data()),
              reinterpret_cast<const T*>(input.data()), d_out_shape_,
              d_input_shape_, d_out_strides_, d_input_strides_, output_size_,
              ndim_, is_out_contiguous_, is_input_contiguous_);
        },
        "CudaCopy::operator()");
  }

 private:
  const int block_size_ =
      std::min(RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize(), 1024);
  CudaDeviceBuffer<Backend> metadata_;

  Tensor::Size* d_input_shape_{nullptr};

  Tensor::Size* d_out_shape_{nullptr};

  Tensor::Stride* d_input_strides_{nullptr};

  Tensor::Stride* d_out_strides_{nullptr};
};

}  // namespace infini::ops

#endif
