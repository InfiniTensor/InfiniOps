#include "linked/torch/mars/ops/dspark_attention/hcop_core.h"

namespace infini::ops {
void Operator<DsparkAttention, Device::Type::kMars, 16>::operator()(
    const Tensor x, const Tensor table, const Tensor pos,
    const std::vector<Tensor> weights, const int64_t ratio,
    const int64_t window, const int64_t prefill, const int64_t offset,
    const int64_t batch, const int64_t length, const int64_t compact,
    Tensor out, const std::vector<Tensor> cache) const {
  using namespace mars::dspark::bridge;
  mars::dspark::bridge::attention(
      stream_, pack(x), pack(table), pack(pos), pack(weights), ratio, window,
      prefill, offset, batch, length, compact, pack(out), pack(cache));
}
}  // namespace infini::ops
