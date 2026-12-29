#ifndef INFINI_OPS_NVIDIA_HC_UP_GATE_KERNEL_H_
#define INFINI_OPS_NVIDIA_HC_UP_GATE_KERNEL_H_

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/hc_up_gate/kernel.h"
#include "native/cuda/ops/hc_up_gate/kernel_v2.cuh"

namespace infini::ops {

template <>
class Operator<HcUpGate, Device::Type::kNvidia>
    : public CudaHcUpGate<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaHcUpGate<Runtime<Device::Type::kNvidia>>::CudaHcUpGate;

  void operator()(const Tensor down, const Tensor weight, const Tensor normed,
                  const Tensor logits, size_t hidden, size_t groups,
                  Tensor mixed, Tensor inject) const override {
    if (dtype_ == DataType::kBFloat16 && lowrank_ == 256 && hc_count_ == 4 &&
        hidden_size_ == 2048 && (rows_ == 1 || rows_ == 2) &&
        Aligned16(weight.data())) {
      using B = __nv_bfloat16;
      auto stream =
          static_cast<Runtime<Device::Type::kNvidia>::Stream>(stream_);
      auto run = [&](auto rows) {
        hc_decode::tile<B, decltype(rows)::value, 8>
            <<<hidden_size_ / 8, 256, 0, stream>>>(
                reinterpret_cast<const B*>(down.data()),
                reinterpret_cast<const B*>(weight.data()),
                reinterpret_cast<const B*>(normed.data()),
                reinterpret_cast<const B*>(logits.data()),
                reinterpret_cast<B*>(mixed.data()),
                reinterpret_cast<B*>(inject.data()), hidden_size_,
                down_row_stride_, inject_row_stride_);
      };
      if (rows_ == 1)
        run(std::integral_constant<int, 1>{});
      else
        run(std::integral_constant<int, 2>{});
      return;
    }
    CudaHcUpGate<Runtime<Device::Type::kNvidia>>::operator()(
        down, weight, normed, logits, hidden, groups, mixed, inject);
  }

  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops
#endif
