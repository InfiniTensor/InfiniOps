#ifndef INFINI_OPS_CUDA_HC_BLOCK_GATE_KERNEL_H_
#define INFINI_OPS_CUDA_HC_BLOCK_GATE_KERNEL_H_

#include <cstddef>

#include "base/hc_block_gate.h"
#include "common/generic_utils.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/kernel_commons.cuh"
#include "native/cuda/ops/hc_block_gate/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaHcBlockGate : public HcBlockGate {
 public:
  CudaHcBlockGate(const Tensor up, const Tensor normed,
                  const Tensor inject_logits, Tensor mixed_out,
                  Tensor inject_out, size_t hidden_size, size_t hc_count)
      : HcBlockGate{up,         normed,      inject_logits, mixed_out,
                    inject_out, hidden_size, hc_count} {}

  void operator()(const Tensor up, const Tensor normed,
                  const Tensor inject_logits, Tensor mixed_out,
                  Tensor inject_out, size_t hidden_size,
                  size_t hc_count) const override {
    const size_t mixed_total = rows_ * hidden_size;
    const size_t inject_total = rows_ * hc_count;
    const size_t total =
        mixed_total > inject_total ? mixed_total : inject_total;
    if (total == 0) return;
    int block_size = RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();
    DispatchFunc<AllFloatTypes, AllCudaBlockSizes>(
        {static_cast<int64_t>(dtype_), block_size}, [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr int kBlockSize = ListGet<1>(list_tag);
          auto cuda_stream =
              static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
          dim3 blockDims(kBlockSize);
          dim3 gridDims(
              static_cast<unsigned int>((total + kBlockSize - 1) / kBlockSize));
          HcBlockGateKernel<T, kBlockSize>
              <<<gridDims, blockDims, 0, cuda_stream>>>(
                  reinterpret_cast<T*>(mixed_out.data()),
                  reinterpret_cast<T*>(inject_out.data()),
                  reinterpret_cast<const T*>(up.data()),
                  reinterpret_cast<const T*>(normed.data()),
                  reinterpret_cast<const T*>(inject_logits.data()), rows_,
                  hidden_size, hc_count, inject_row_stride_);
        });
  }
};

}  // namespace infini::ops
#endif
