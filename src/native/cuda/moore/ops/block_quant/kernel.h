#ifndef INFINI_OPS_MOORE_BLOCK_QUANT_KERNEL_H_
#define INFINI_OPS_MOORE_BLOCK_QUANT_KERNEL_H_

#include "base/block_quant.h"
#include "group.cuh"

namespace infini::ops {
namespace moore_block_quant_detail {
template <typename T, int GroupSize>
__global__ void Quantize(const T* input, uint8_t* out, float* scales,
                         size_t groups) {
  QuantizeGroup<T, GroupSize>(input, out, scales, groups, blockIdx.x);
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
