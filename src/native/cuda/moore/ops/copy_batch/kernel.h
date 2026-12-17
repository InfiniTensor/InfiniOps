#ifndef INFINI_OPS_MOORE_COPY_BATCH_KERNEL_H_
#define INFINI_OPS_MOORE_COPY_BATCH_KERNEL_H_

#include <musa_runtime.h>

#include "base/copy_batch.h"
#include "kernel.cuh"

namespace infini::ops {

template <>
class Operator<CopyBatch, Device::Type::kMoore> : public CopyBatch {
 public:
  bool capture_safe() const override { return true; }
  using CopyBatch::CopyBatch;
  void operator()(const std::vector<Tensor> inputs, const Tensor indices,
                  std::vector<Tensor> outputs) const override {
    if (!indices.numel()) return;
    for (size_t begin = 0; begin < inputs.size(); begin += 64) {
      moore_copy_batch_detail::Batch batch{};
      const auto count = std::min<size_t>(64, inputs.size() - begin);
      for (size_t i = 0; i < count; ++i) {
        const auto j = begin + i;
        batch.copies[i] = {
            static_cast<const uint8_t*>(inputs[j].data()),
            static_cast<uint8_t*>(outputs[j].data()),
            inputs[j].size(1) * kDataTypeToSize.at(inputs[j].dtype())};
      }
      moore_copy_batch_detail::
          RunIndexed<<<dim3(indices.numel(), count), 128, 0,
                       static_cast<musaStream_t>(stream_)>>>(
              batch, static_cast<const int64_t*>(indices.data()));
    }
    const auto status = musaGetLastError();
    assert(status == musaSuccess);
  }
  void operator()(const std::vector<Tensor> inputs,
                  std::vector<Tensor> outputs) const override {
    for (size_t begin = 0; begin < inputs.size(); begin += 64) {
      moore_copy_batch_detail::Batch batch{};
      const auto count = std::min<size_t>(64, inputs.size() - begin);
      size_t bytes = 0;
      for (size_t i = 0; i < count; ++i) {
        const auto n = inputs[begin + i].numel() *
                       kDataTypeToSize.at(inputs[begin + i].dtype());
        batch.copies[i] = {
            static_cast<const uint8_t*>(inputs[begin + i].data()),
            static_cast<uint8_t*>(outputs[begin + i].data()), n};
        bytes = std::max(bytes, n);
      }
      if (bytes)
        moore_copy_batch_detail::
            Run<<<dim3(std::min<size_t>(128, (bytes + 4095) / 4096), count),
                  256, 0, static_cast<musaStream_t>(stream_)>>>(batch);
    }
    const auto status = musaGetLastError();
    assert(status == musaSuccess);
  }
};
}  // namespace infini::ops
#endif
