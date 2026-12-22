#ifndef INFINI_OPS_MOORE_SILU_AND_MUL_PACKED_H_
#define INFINI_OPS_MOORE_SILU_AND_MUL_PACKED_H_

#include "kernel.h"

namespace infini::ops {
namespace moore_silu_and_mul_detail {

constexpr size_t kPackedElements = sizeof(uint4) / sizeof(__mt_bfloat16);
constexpr unsigned int kThreads = 128;

static __global__ void PackedBFloat16(const uint4* input, uint4* out,
                                      size_t columns) {
  const auto* gate = input + 2 * blockIdx.x * columns;
  const auto* up = gate + columns;
  auto* output = out + blockIdx.x * columns;
  using MooreCaster = Caster<Device::Type::kMoore>;
  for (size_t i = threadIdx.x; i < columns; i += blockDim.x) {
    const uint4 gate_pack = gate[i];
    const uint4 up_pack = up[i];
    uint4 result;
    const auto* gate_values =
        reinterpret_cast<const __mt_bfloat16*>(&gate_pack);
    const auto* up_values = reinterpret_cast<const __mt_bfloat16*>(&up_pack);
    auto* values = reinterpret_cast<__mt_bfloat16*>(&result);
#pragma unroll
    for (size_t j = 0; j < kPackedElements; ++j) {
      const float gate_value = MooreCaster::Cast<float>(gate_values[j]);
      const float up_value = MooreCaster::Cast<float>(up_values[j]);
      const float sigmoid =
          detail::SiluAndMulSigmoid<Device::Type::kMoore>(gate_value);
      values[j] = MooreCaster::Cast<__mt_bfloat16>(
          __fmul_rn(__fmul_rn(gate_value, sigmoid), up_value));
    }
    output[i] = result;
  }
}

}  // namespace moore_silu_and_mul_detail

template <>
class Operator<SiluAndMul, Device::Type::kMoore, 1> : public SiluAndMul {
 public:
  using SiluAndMul::SiluAndMul;

  static bool supports(const Tensor& input, const Tensor& out) {
    return input.dtype() == DataType::kBFloat16 &&
           out.dtype() == input.dtype() && input.IsContiguous() &&
           out.IsContiguous() &&
           out.size(-1) % moore_silu_and_mul_detail::kPackedElements == 0 &&
           reinterpret_cast<uintptr_t>(input.data()) % alignof(uint4) == 0 &&
           reinterpret_cast<uintptr_t>(out.data()) % alignof(uint4) == 0;
  }

  bool capture_safe() const override { return true; }

  void operator()(const Tensor input, Tensor out) const override {
    if (!output_size_) return;
    using namespace moore_silu_and_mul_detail;
    PackedBFloat16<<<output_size_ / hidden_size_, kThreads, 0,
                     static_cast<musaStream_t>(stream_)>>>(
        static_cast<const uint4*>(input.data()),
        static_cast<uint4*>(out.data()), hidden_size_ / kPackedElements);
  }
};

}  // namespace infini::ops

#endif
