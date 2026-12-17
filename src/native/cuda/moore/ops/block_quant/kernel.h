#ifndef INFINI_OPS_MOORE_BLOCK_QUANT_KERNEL_H_
#define INFINI_OPS_MOORE_BLOCK_QUANT_KERNEL_H_

#include "base/block_quant.h"
#include "native/cuda/moore/quantization.cuh"

namespace infini::ops {
namespace moore_block_quant_detail {
template <typename T, int GroupSize>
__global__ void Quantize(const T* input, uint8_t* out, float* scales,
                         size_t groups) {
  const size_t group =
      static_cast<size_t>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
  if (group >= groups) return;
  const int lane = threadIdx.x % 32;
  float values[GroupSize / 32];
  float maximum = 0;
#pragma unroll
  for (int i = 0; i < GroupSize / 32; ++i) {
    values[i] = Caster<Device::Type::kMoore>::Cast<float>(
        input[group * GroupSize + lane + i * 32]);
    maximum = fmaxf(maximum, fabsf(values[i]));
  }
  for (int offset = 16; offset; offset /= 2)
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, offset));
  const float scale = moore_quantization_detail::PowerOfTwoScale(
      fmaxf(maximum, 1e-4f) / 448.0f);
  if (!lane) scales[group] = scale;
#pragma unroll
  for (int i = 0; i < GroupSize / 32; ++i) {
    const float value = fminf(448.0f, fmaxf(-448.0f, values[i] / scale));
    out[group * GroupSize + lane + i * 32] = __mt_fp8_e4m3(value).__x;
  }
}
}  // namespace moore_block_quant_detail

template <>
class Operator<BlockQuant, Device::Type::kMoore> : public BlockQuant {
 public:
  static bool supports(const Tensor input, const int64_t group_size,
                       const Tensor out, const Tensor scale) {
    if ((input.dtype() != DataType::kBFloat16 &&
         input.dtype() != DataType::kFloat32) ||
        out.dtype() != DataType::kUInt8 ||
        scale.dtype() != DataType::kFloat32 ||
        (group_size != 64 && group_size != 128))
      return false;
    for (const auto tensor : {input, out, scale})
      if (tensor.numel() && !tensor.IsContiguous()) return false;
    return true;
  }

  bool capture_safe() const override { return true; }

  Operator(const Tensor input, const int64_t group_size, Tensor out,
           Tensor scale)
      : BlockQuant(input, group_size, out, scale) {
    assert(supports(input, group_size, out, scale));
  }

  void operator()(const Tensor input, const int64_t group_size, Tensor out,
                  Tensor scale) const override {
    if (!input.numel()) return;
    DispatchFunc<List<DataType::kBFloat16, DataType::kFloat32>>(
        input.dtype(),
        [&](auto tag) {
          using T = TypeMapType<Device::Type::kMoore, decltype(tag)::value>;
          DispatchFunc<int64_t, 64, 128>(
              group_size,
              [&](auto group) {
                constexpr int size = decltype(group)::value;
                const auto groups = input.numel() / size;
                constexpr int threads = 256;
                moore_block_quant_detail::Quantize<T, size>
                    <<<(groups + threads / 32 - 1) / (threads / 32), threads, 0,
                       static_cast<musaStream_t>(stream_)>>>(
                        static_cast<const T*>(input.data()),
                        static_cast<uint8_t*>(out.data()),
                        static_cast<float*>(scale.data()), groups);
              },
              "Moore BlockQuant group size");
        },
        "Moore BlockQuant");
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess && "Moore BlockQuant launch failed.");
  }
};
}  // namespace infini::ops
#endif
