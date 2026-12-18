#pragma once

#include <stdexcept>
#include <type_traits>

#include "base/deepseek_v4_q_lora_quant.h"
#include "dispatcher.h"
#include "native/cuda/iluvatar/caster.cuh"
#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/iluvatar/runtime_utils.h"
#include "native/cuda/ops/rms_norm/kernel.cuh"

namespace infini::ops {
namespace iluvatar_q_lora_quant {

template <unsigned Block, unsigned kWidth>
static __global__ void NormalizeAndQuantize(const __nv_bfloat16* input,
                                            const __nv_bfloat16* weight,
                                            float epsilon,
                                            __nv_bfloat16* normalized,
                                            int8_t* packed, float* scale,
                                            size_t input_stride) {
  const unsigned t = threadIdx.x;
  const size_t row = blockIdx.x;
  input += row * input_stride;
  normalized += row * kWidth;
  packed += row * kWidth;
  constexpr auto dev = Device::Type::kIluvatar;
  // Match the standalone RMSNorm reduction, operand order and BF16 rounding.
  const float ss = SumSquared<Block, dev, __nv_bfloat16, float>(input, kWidth);
  __shared__ float inv, peak;
  if (!t) inv = rsqrtf(ss / float(kWidth) + epsilon);
  __syncthreads();
  float local = 1.e-10f;
  float values[(kWidth + Block - 1) / Block];
#pragma unroll
  for (unsigned j = 0; j < (kWidth + Block - 1) / Block; ++j) {
    const unsigned i = t + j * Block;
    if (i < kWidth) {
      const float v =
          __bfloat162float(input[i]) * __bfloat162float(weight[i]) * inv;
      const auto bf = __float2bfloat16(v);
      normalized[i] = bf;
      values[j] = __bfloat162float(bf);
      local = fmaxf(local, fabsf(values[j]));
    }
  }
  using Reduce = cub::BlockReduce<float, Block>;
  __shared__ typename Reduce::TempStorage storage;
  const float maximum = Reduce(storage).Reduce(local, cub::Max());
  if (!t) {
    peak = maximum;
    scale[row] = maximum / 127.f;
  }
  __syncthreads();
  const float inverse = 127.f / peak;
#pragma unroll
  for (unsigned j = 0; j < (kWidth + Block - 1) / Block; ++j) {
    const unsigned i = t + j * Block;
    if (i < kWidth)
      packed[i] = max(-127, min(127, __float2int_rn(values[j] * inverse)));
  }
}
}  // namespace iluvatar_q_lora_quant

template <>
class Operator<DeepseekV4QLoraQuant, Device::Type::kIluvatar>
    : public DeepseekV4QLoraQuant {
 public:
  using DeepseekV4QLoraQuant::DeepseekV4QLoraQuant;

  bool capture_safe() const override { return true; }

  static bool supports(Tensor input, Tensor weight, float epsilon,
                       Tensor normalized, Tensor packed, Tensor scale) {
    using namespace iluvatar_q_lora_quant;
    return input.device().type() == Device::Type::kIluvatar &&
           input.device() == weight.device() &&
           input.device() == normalized.device() &&
           input.device() == packed.device() &&
           input.device() == scale.device() && input.ndim() == 2 &&
           (input.size(1) == 1024 || input.size(1) == 4096) &&
           input.dtype() == DataType::kBFloat16 && input.stride(1) == 1 &&
           (input.IsContiguous() ||
            (input.size(1) == 1024 && input.stride(0) == 1536)) &&
           weight.dtype() == input.dtype() &&
           weight.shape() == Tensor::Shape{input.size(1)} &&
           weight.IsContiguous() && normalized.dtype() == input.dtype() &&
           normalized.shape() == input.shape() && normalized.IsContiguous() &&
           packed.dtype() == DataType::kInt8 &&
           packed.shape() == input.shape() && packed.IsContiguous() &&
           scale.dtype() == DataType::kFloat32 &&
           scale.shape() == Tensor::Shape{input.size(0), 1} &&
           scale.IsContiguous() && epsilon > 0;
  }

  void operator()(Tensor input, Tensor weight, float epsilon, Tensor normalized,
                  Tensor packed, Tensor scale) const override {
    using namespace iluvatar_q_lora_quant;
    if (!supports(input, weight, epsilon, normalized, packed, scale))
      throw std::invalid_argument(
          "Unsupported Iluvatar DeepSeek V4 Q LoRA geometry");
    if (!input.size(0)) return;
    const int threads =
        RuntimeUtils<Device::Type::kIluvatar>::GetOptimalBlockSize();
    DispatchFunc<AllCudaBlockSizes>(
        {threads},
        [&](auto tag) {
          constexpr unsigned block = ListGet<0>(tag);
          auto launch = [&](auto width) {
            NormalizeAndQuantize<block, decltype(width)::value>
                <<<input.size(0), block, 0,
                   static_cast<cudaStream_t>(stream_)>>>(
                    static_cast<const __nv_bfloat16*>(input.data()),
                    static_cast<const __nv_bfloat16*>(weight.data()), epsilon,
                    static_cast<__nv_bfloat16*>(normalized.data()),
                    static_cast<int8_t*>(packed.data()),
                    static_cast<float*>(scale.data()), input.stride(0));
          };
          if (input.size(1) == 4096)
            launch(std::integral_constant<unsigned, 4096>{});
          else
            launch(std::integral_constant<unsigned, 1024>{});
        },
        "Iluvatar Q LoRA quantization");
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("Iluvatar DeepSeek V4 Q LoRA launch failed");
  }
};
}  // namespace infini::ops
