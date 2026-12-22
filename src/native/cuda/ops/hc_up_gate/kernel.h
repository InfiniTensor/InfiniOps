#ifndef INFINI_OPS_CUDA_HC_UP_GATE_KERNEL_H_
#define INFINI_OPS_CUDA_HC_UP_GATE_KERNEL_H_

#include <cstddef>

#include "base/hc_up_gate.h"
#include "common/generic_utils.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/hc_up_gate/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaHcUpGate : public HcUpGate {
 public:
  using HcUpGate::HcUpGate;

  void operator()(const Tensor down, const Tensor weight, const Tensor normed,
                  const Tensor inject_logits, size_t hidden_size,
                  size_t hc_count, Tensor mixed_out,
                  Tensor inject_out) const override {
    const size_t outputs = rows_ * hidden_size_;
    if (outputs == 0) return;
    DispatchFunc<ReducedFloatTypes>(
        {static_cast<int64_t>(dtype_)},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          const auto launch = [&](auto tag) {
            constexpr bool aligned = decltype(tag)::value;

            constexpr int kWarps = 8;
            auto cuda_stream =
                static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
            const size_t blocks = (outputs + kWarps - 1) / kWarps;
            HcUpGateKernel<Backend::kDeviceType, T, kWarps, aligned>
                <<<static_cast<unsigned int>(blocks), kWarps * 32, 0,
                   cuda_stream>>>(
                    reinterpret_cast<T*>(mixed_out.data()),
                    reinterpret_cast<T*>(inject_out.data()),
                    reinterpret_cast<const T*>(down.data()),
                    reinterpret_cast<const T*>(weight.data()),
                    reinterpret_cast<const T*>(normed.data()),
                    reinterpret_cast<const T*>(inject_logits.data()), rows_,
                    hidden_size_, hc_count_, lowrank_, down_row_stride_,
                    inject_row_stride_);
          };
          if (Aligned16(down.data()) && Aligned16(weight.data()) &&
              (rows_ == 1 || down_row_stride_ % 8 == 0))
            launch(std::true_type{});
          else
            launch(std::false_type{});
        },
        "CudaHcUpGate::operator()");
  }
};

}  // namespace infini::ops
#endif
