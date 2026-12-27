#ifndef INFINI_OPS_MOORE_BLOCK_QUANT_DEQUANT_KERNEL_H_
#define INFINI_OPS_MOORE_BLOCK_QUANT_DEQUANT_KERNEL_H_

#include "base/block_quant_dequant.h"
#include "native/cuda/moore/quantization.cuh"

namespace infini::ops {
template <>
class Operator<BlockQuantDequant, Device::Type::kMoore>
    : public BlockQuantDequant {
 public:
  using BlockQuantDequant::BlockQuantDequant;
  void operator()(const Tensor input, const std::string format,
                  const int64_t group_size, Tensor out) const override {
    CheckAlias(input, out);
    if (!input.numel()) return;
    DispatchFunc<List<DataType::kBFloat16, DataType::kFloat32>>(
        input.dtype(),
        [&](auto tag) {
          using T = TypeMapType<Device::Type::kMoore, decltype(tag)::value>;
          DispatchFunc<int64_t, 32, 64, 128>(
              group_size,
              [&](auto group) {
                constexpr int size = decltype(group)::value;
                const auto groups = input.numel() / size;
                constexpr int threads = 256;
                moore_quantization_detail::QuantizeDequant<T, size, size == 32>
                    <<<(groups + threads / 32 - 1) / (threads / 32), threads, 0,
                       static_cast<musaStream_t>(stream_)>>>(
                        static_cast<const T*>(input.data()),
                        static_cast<T*>(out.data()), groups);
              },
              "Moore BlockQuantDequant group size");
        },
        "Moore BlockQuantDequant");
    [[maybe_unused]] const auto status = musaGetLastError();
    assert(status == musaSuccess && "Moore BlockQuantDequant launch failed.");
  }
};
}  // namespace infini::ops
#endif
