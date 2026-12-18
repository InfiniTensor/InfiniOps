#include "linked/torch/mars/ops/dspark_update/hcop_core.h"

namespace infini::ops {
void Operator<DsparkUpdate, Device::Type::kMars, 16>::operator()(
    const Tensor features, const Tensor pos, const Tensor table,
    const std::vector<Tensor> weights, const std::vector<Tensor> accepted,
    const std::vector<Tensor> windows) const {
  using namespace mars::dspark::bridge;
  mars::dspark::bridge::update(stream_, pack(features), pack(pos), pack(table),
                               pack(weights), pack(accepted), pack(windows));
}
}  // namespace infini::ops
