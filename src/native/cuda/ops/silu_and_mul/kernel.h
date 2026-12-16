#ifndef INFINI_OPS_CUDA_SILU_AND_MUL_KERNEL_H_
#define INFINI_OPS_CUDA_SILU_AND_MUL_KERNEL_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "base/silu_and_mul.h"
#include "common/generic_utils.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/ops/silu_and_mul/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {
// A block stays inside one gate row, avoiding per-element 64-bit division.
template <Device::Type kDev, typename T>
__global__ void SiluContiguousRows(T* out, const T* in, size_t width,
                                   unsigned blocks_per_row) {
  const size_t row = blockIdx.x / blocks_per_row;
  const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t gate = idx + row * width;
  float x = Caster<kDev>::template Cast<float>(in[gate]);
  float y = Caster<kDev>::template Cast<float>(in[gate + width]);
  float sigmoid = __frcp_rn(__fadd_rn(1.0f, __expf(-x)));
  out[idx] = Caster<kDev>::template Cast<T>(
      __fmul_rn(__fmul_rn(x, sigmoid), y));
}

template <typename Backend>
class CudaSiluAndMul : public SiluAndMul {
 public:
  CudaSiluAndMul(const Tensor input, Tensor out) : SiluAndMul{input, out} {
    if (output_size_ == 0 || (is_input_contiguous_ && is_out_contiguous_))
      return;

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

    if (Backend::Memcpy(d_metadata_, metadata.data(), metadata_size,
                        Backend::kMemcpyHostToDevice) != Backend::kSuccess)
      throw std::runtime_error("CudaSiluAndMul metadata copy failed");
  }

  void operator()(const Tensor input, Tensor out) const override {
    if (output_size_ == 0) {
      return;
    }

    using BFloat16 = TypeMapType<Backend::kDeviceType, DataType::kBFloat16>;
    using Pack = detail::SiluBf16Pack<BFloat16>;
    if (out_type_ == DataType::kBFloat16 && is_input_contiguous_ &&
        is_out_contiguous_ && hidden_size_ >= 1024 && hidden_size_ % 8 == 0 &&
        reinterpret_cast<uintptr_t>(input.data()) % alignof(Pack) == 0 &&
        reinterpret_cast<uintptr_t>(out.data()) % alignof(Pack) == 0) {
      const size_t rows = output_size_ / hidden_size_;
      // The flat kernel wins on small outputs on A100 and PPU-ZW810E.
      // Other backends benefit from packing even at 16 x 1024.
      constexpr size_t kFlatLimit =
          Backend::kDeviceType == Device::Type::kNvidia  ? 108 * 1024
          : Backend::kDeviceType == Device::Type::kThead ? 120 * 1024
                                                         : 0;
      // Keep small decode batches flat. grid.y is 16-bit.
      if (rows >= 16 && rows <= 65535 && output_size_ > kFlatLimit) {
        constexpr unsigned int kThreads = 128;
        const size_t row_packs = hidden_size_ / 8;
        const dim3 grid(utils::CeilDiv(row_packs, size_t{kThreads}), rows);
        detail::SiluAndMulPackedBf16<Backend::kDeviceType, BFloat16, kThreads>
            <<<grid, kThreads, 0,
               static_cast<typename Backend::Stream>(stream_ ? stream_ : 0)>>>(
                reinterpret_cast<const Pack*>(input.data()),
                reinterpret_cast<Pack*>(out.data()), row_packs);
        return;
      }
    }

    DispatchFunc<AllFloatTypes, AllCudaBlockSizes>(
        {static_cast<int64_t>(out_type_), block_size_},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr int kBlockSize = ListGet<1>(list_tag);

          auto cuda_stream =
              static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
          dim3 blockDims(
              std::min(static_cast<Tensor::Size>(block_size_), output_size_));
          dim3 gridDims(utils::CeilDiv(output_size_, blockDims.x));

          T* d_out = reinterpret_cast<T*>(out.data());
          const T* d_input = reinterpret_cast<const T*>(input.data());
          if constexpr ((Backend::kDeviceType == Device::Type::kNvidia ||
                         Backend::kDeviceType == Device::Type::kMars) &&
                        (IsFP16<Backend::kDeviceType, T> ||
                         IsBFloat16<Backend::kDeviceType, T>)) {
            if (is_input_contiguous_ && is_out_contiguous_ &&
                hidden_size_ % 256 == 0 && output_size_ / 256 <= 0x7fffffff) {
              SiluContiguousRows<Backend::kDeviceType, T>
                  <<<output_size_ / 256, 256, 0, cuda_stream>>>(
                      d_out, d_input, hidden_size_, hidden_size_ / 256);
              return;
            }
          }
          SiluAndMulKernel<Backend::kDeviceType, T, kBlockSize>
              <<<gridDims, blockDims, 0, cuda_stream>>>(
                  d_out, d_input, d_out_shape_, d_input_shape_, d_out_strides_,
                  d_input_strides_, output_size_, ndim_, hidden_size_,
                  is_out_contiguous_, is_input_contiguous_);
        },
        "CudaSiluAndMul::operator()");
  }

 private:
  const int block_size_ =
      RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();
  CudaDeviceBuffer<Backend> metadata_;

  Tensor::Size* d_input_shape_{nullptr};

  Tensor::Size* d_out_shape_{nullptr};

  Tensor::Stride* d_input_strides_{nullptr};

  Tensor::Stride* d_out_strides_{nullptr};
};

}  // namespace infini::ops

#endif
