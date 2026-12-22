#pragma once
#include "operator.h"

namespace infini::ops {
class DsparkAttention : public Operator<DsparkAttention> {
 public:
  DsparkAttention(const Tensor x, const Tensor table, const Tensor pos,
                  const std::vector<Tensor> weights, const int64_t ratio,
                  const int64_t window, const int64_t prefill,
                  const int64_t offset, const int64_t batch,
                  const int64_t length, const int64_t compact, Tensor out,
                  const std::vector<Tensor> cache) {}
  virtual void operator()(const Tensor x, const Tensor table, const Tensor pos,
                          const std::vector<Tensor> weights,
                          const int64_t ratio, const int64_t window,
                          const int64_t prefill, const int64_t offset,
                          const int64_t batch, const int64_t length,
                          const int64_t compact, Tensor out,
                          const std::vector<Tensor> cache) const = 0;
};
}  // namespace infini::ops
