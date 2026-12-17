#include "linked/torch/mars/ops/dspark_head/hcop_core.h"

namespace infini::ops {
void Operator<DsparkHead, Device::Type::kMars, 16>::operator()(
    const Tensor x, const Tensor fn, const Tensor scale, const Tensor base,
    const Tensor norm, const Tensor weight, const int64_t batch,
    const int64_t length, const int64_t prefill, Tensor logits) const {
  using namespace mars::dspark::bridge;
  mars::dspark::bridge::head(stream_, pack(x), pack(fn), pack(scale),
                             pack(base), pack(norm), pack(weight), batch,
                             length, prefill, pack(logits));
}
}  // namespace infini::ops
