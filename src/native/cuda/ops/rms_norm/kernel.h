#ifndef INFINI_OPS_CUDA_RMS_NORM_KERNEL_H_
#define INFINI_OPS_CUDA_RMS_NORM_KERNEL_H_

#include <cassert>
#include <cstdint>

#include "base/rms_norm.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/rms_norm/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {
// Use one warp per 128-wide head. Keep four values in registers across
// the reduction instead of re-reading each row from global memory.
#if (defined(__CUDACC__) && !defined(__HIPCC__)) || defined(WITH_MARS)
template <typename T>
__global__ void AsrRms128(T* out, const T* in, const T* weight,
                          int64_t sx, int64_t sy, int heads, float eps) {
  int lane = threadIdx.x;
  int head = blockIdx.x * 8 + threadIdx.y;
  if (head >= heads) return;
  const T* x = in + blockIdx.y * sx + head * 128;
  T* y = out + blockIdx.y * sy + head * 128;
  float v[4];
  float sum = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = static_cast<float>(x[lane + 32 * i]);
    sum += v[i] * v[i];
  }
#pragma unroll
  for (int i = 16; i > 0; i >>= 1)
#if defined(WITH_MARS)
    sum += __shfl_xor_sync(~0ULL, sum, i, 32);
#else
    sum += __shfl_xor_sync(0xffffffff, sum, i);
#endif
  float rms = rsqrtf(sum / 128 + eps);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int j = lane + i * 32;
    y[j] = static_cast<T>(v[i] * static_cast<float>(weight[j]) * rms);
  }
}
#endif

template <typename Backend>
class CudaRmsNorm : public RmsNorm {
 public:
  using RmsNorm::RmsNorm;

  static bool supports(const Tensor input, const Tensor weight, float,
                       const Tensor out) {
    return NativeSupports(input, weight, out);
  }

  static bool supports(const Tensor input, const Tensor weight,
                       const Tensor out) {
    return NativeSupports(input, weight, out);
  }

  void operator()(const Tensor input, const Tensor weight, float eps,
                  Tensor out) const override {
    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);

    auto stride_input_batch = input_strides_.size() > 1 ? input_strides_[0] : 0;
    auto stride_input_nhead =
        input_strides_.size() > 1 ? input_strides_[1] : input_strides_[0];
    auto stride_out_batch = out_strides_.size() > 1 ? out_strides_[0] : 0;
    auto stride_out_nhead =
        out_strides_.size() > 1 ? out_strides_[1] : out_strides_[0];

    uint32_t num_blocks = static_cast<uint32_t>(batch_size_ * nhead_);

    assert(out.dtype() == input.dtype());
#if (defined(__CUDACC__) && !defined(__HIPCC__)) || defined(WITH_MARS)
    if constexpr (Backend::kDeviceType == Device::Type::kNvidia ||
                  Backend::kDeviceType == Device::Type::kMars) {
      if (dim_ == 128 && batch_size_ > 0 && batch_size_ <= 65535 &&
          nhead_ > 0 && nhead_ <= 256 && (Backend::kDeviceType != Device::Type::kMars || nhead_ % 2 == 0) && stride_input_nhead == 128 &&
          stride_out_nhead == 128 && input.dtype() == DataType::kBFloat16 &&
          weight.dtype() == DataType::kBFloat16) {
        using Bf = TypeMapType<Backend::kDeviceType, DataType::kBFloat16>;
        AsrRms128<Bf><<<dim3((nhead_ + 7) / 8, batch_size_), dim3(32, 8),
                        0, cuda_stream>>>(
            reinterpret_cast<Bf*>(out.data()), reinterpret_cast<const Bf*>(input.data()),
            reinterpret_cast<const Bf*>(weight.data()), stride_input_batch,
            stride_out_batch, nhead_, eps);
        return;
      }
    }
#endif

    int block_size = RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();
    if constexpr (Backend::kDeviceType == Device::Type::kNvidia ||
                  Backend::kDeviceType == Device::Type::kMars) {
      if (dim_ <= 128) block_size = 128;
    }

    DispatchFunc<ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>,
                 ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>,
                 AllCudaBlockSizes>(
        {static_cast<int64_t>(out.dtype()),
         static_cast<int64_t>(weight.dtype()), block_size},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          using TWeight =
              TypeMapType<Backend::kDeviceType, ListGet<1>(list_tag)>;
          constexpr int kBlockSize = ListGet<2>(list_tag);

          RmsNormKernel<kBlockSize, Backend::kDeviceType, float, T, TWeight>
              <<<num_blocks, kBlockSize, 0, cuda_stream>>>(
                  reinterpret_cast<T*>(out.data()), stride_out_batch,
                  stride_out_nhead, reinterpret_cast<const T*>(input.data()),
                  stride_input_batch, stride_input_nhead,
                  reinterpret_cast<const TWeight*>(weight.data()), nhead_, dim_,
                  eps);
        },
        "CudaRmsNorm::operator()");
  }
};

}  // namespace infini::ops

#endif
