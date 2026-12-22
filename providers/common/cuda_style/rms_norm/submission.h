#pragma once

#include <infini/ops/runtime.h>

#include "dispatcher.h"
#include "native/cuda/ops/rms_norm/kernel.cuh"
#include "native/cuda/runtime_utils.h"

#include <cstddef>
#include <cstdint>

namespace infini::ops::cuda_style {

// The frozen disjoint kernel declares x and y restrict. An exact input alias
// uses a single data pointer and the same frozen reduction and arithmetic.
template <unsigned BlockSize, Device::Type DeviceType, class Data, class Weight>
__global__ void rms_norm_in_place(Data *data, std::int64_t batch_stride,
                                  std::int64_t head_stride, const Weight *weight,
                                  std::size_t heads, std::size_t width, float eps) {
  auto *row = data + (blockIdx.x / heads) * batch_stride +
              (blockIdx.x % heads) * head_stride;
  float squared = SumSquared<BlockSize, DeviceType, Data, float>(row, width);
  __shared__ float scale;
  if (threadIdx.x == 0)
    scale = rsqrtf(squared / Caster<DeviceType>::template Cast<float>(width) + eps);
  __syncthreads();
  for (std::size_t col = threadIdx.x; col < width; col += BlockSize) {
    row[col] = Caster<DeviceType>::template Cast<Data>(
        Caster<DeviceType>::template Cast<float>(row[col]) *
        Caster<DeviceType>::template Cast<float>(weight[col]) * scale);
  }
}

struct RmsNormLaunch {
  std::size_t heads, width;
  std::uint32_t rows;
  std::int64_t in_batch, in_head, out_batch, out_head;
  int block_size;
};

template <class Backend, bool ExactInPlace>
void submit_rms_norm(typename Backend::Stream stream, const Tensor &input,
                     const Tensor &weight, float eps, const Tensor &out,
                     const RmsNormLaunch &launch, const char *name) {
  constexpr auto device = Backend::kDeviceType;
  using DTypes = ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>;
  DispatchFunc<DTypes, DTypes, AllCudaBlockSizes>(
      {static_cast<std::int64_t>(out.dtype()), static_cast<std::int64_t>(weight.dtype()),
       launch.block_size},
      [&](auto tag) {
        using Data = TypeMapType<device, ListGet<0>(tag)>;
        using Weight = TypeMapType<device, ListGet<1>(tag)>;
        constexpr int block_size = ListGet<2>(tag);
        auto *output = static_cast<Data *>(const_cast<void *>(out.data()));
        const auto *weights = static_cast<const Weight *>(weight.data());
        if constexpr (ExactInPlace) {
          if (input.data() == out.data()) {
            rms_norm_in_place<block_size, device, Data, Weight>
                <<<launch.rows, block_size, 0, stream>>>(
                    output, launch.out_batch, launch.out_head,
                    weights, launch.heads, launch.width, eps);
            return;
          }
        }
        RmsNormKernel<block_size, device, float, Data, Weight>
            <<<launch.rows, block_size, 0, stream>>>(
                output, launch.out_batch, launch.out_head,
                static_cast<const Data *>(input.data()), launch.in_batch, launch.in_head,
                weights, launch.heads, launch.width, eps);
      },
      name);
}

template <class Backend, bool FrozenNative = false>
class RmsNormSubmission {
public:
  RmsNormSubmission(const Tensor &input, const Tensor &out, int block = 0) {
    const auto heads = out.ndim() == 3 ? out.size(1) : 1;
    const auto rows = out.numel() ? static_cast<std::uint32_t>(out.size(0) * heads) : 0;
    launch_ = {static_cast<std::size_t>(heads), static_cast<std::size_t>(out.size(-1)), rows,
               input.stride(0), input.stride(1), out.stride(0), out.stride(1),
               rows ? (block ? block : RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize()) : 0};
  }

  // A compatibility adapter may supply the layout already normalized by its
  // frozen base. It does not submit work or choose a different implementation.
  explicit RmsNormSubmission(const RmsNormLaunch &launch) : launch_(launch) {}

  void run(typename Backend::Stream stream, const Tensor &input,
           const Tensor &weight, float eps, const Tensor &out) const {
    if constexpr (!FrozenNative) {
      if (!launch_.rows)
        return;
      submit_rms_norm<Backend, true>(stream, input, weight, eps, out,
                                    launch_, "CUDA-style RMSNorm");
    } else {
      // Preserve the fixed native launch policy, including when block size is
      // queried and the original zero-row launch. This branch is compiled out
      // of modern and Tensor submissions.
      auto launch = launch_;
      launch.block_size = RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();
      submit_rms_norm<Backend, false>(stream, input, weight, eps, out,
                                     launch, "CudaRmsNorm::operator()");
    }
  }

private:
  RmsNormLaunch launch_;
};

} // namespace infini::ops::cuda_style
