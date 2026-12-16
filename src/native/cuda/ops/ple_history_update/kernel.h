#ifndef INFINI_OPS_CUDA_PLE_HISTORY_UPDATE_KERNEL_H_
#define INFINI_OPS_CUDA_PLE_HISTORY_UPDATE_KERNEL_H_

#include <cstdint>

#include "base/ple_history_update.h"
#include "common/generic_utils.h"
#include "native/cuda/ops/ple_history_update/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaPleHistoryUpdate : public PleHistoryUpdate {
 public:
  using PleHistoryUpdate::PleHistoryUpdate;

  void operator()(Tensor history, const Tensor ids, const Tensor init_indices,
                  const Tensor final_indices, int64_t sequence) const override {
    const int64_t batch = static_cast<int64_t>(init_indices.numel());
    if (batch == 0) return;
    constexpr int kBlockSize = 256;
    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    const unsigned grid =
        static_cast<unsigned>((batch + kBlockSize - 1) / kBlockSize);
    PleHistoryUpdateKernel<kBlockSize><<<grid, kBlockSize, 0, cuda_stream>>>(
        reinterpret_cast<int64_t*>(history.data()),
        reinterpret_cast<const int64_t*>(ids.data()), init_indices.data(),
        final_indices.data(), init_indices.dtype() == DataType::kInt64, batch,
        static_cast<int64_t>(history.size(1)), sequence, history.size(0));
  }
};

}  // namespace infini::ops
#endif
