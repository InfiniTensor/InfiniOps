#include "linked/torch/mars/ops/dspark_feed_forward/hcop_moe.h"

namespace infini::ops {
void Operator<DsparkFeedForward, Device::Type::kMars, 16>::operator()(
    const Tensor x, const Tensor ids, const Tensor gate, const Tensor route,
    const Tensor up, const Tensor up_scale, const Tensor down,
    const Tensor down_scale, const Tensor shared_up, const Tensor shared_us,
    const Tensor shared_down, const Tensor shared_ds, const int64_t hashed,
    Tensor routed, Tensor shared) const {
  using namespace mars::dspark::bridge;
  mars::dspark::bridge::feed_forward(
      stream_, pack(x), pack(ids), pack(gate), pack(route), pack(up),
      pack(up_scale), pack(down), pack(down_scale), pack(shared_up),
      pack(shared_us), pack(shared_down), pack(shared_ds), hashed, pack(routed),
      pack(shared));
}
}  // namespace infini::ops
