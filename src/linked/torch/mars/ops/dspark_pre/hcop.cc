#include "linked/torch/mars/ops/dspark_pre/hcop.h"

namespace infini::ops {
void Operator<DsparkPre, Device::Type::kMars, 16>::operator()(
    const Tensor x, const Tensor fn, const Tensor scale, const Tensor base,
    const Tensor norm, Tensor hidden, Tensor alpha, Tensor beta) const {
  using namespace mars::dspark::bridge;
  mars::dspark::bridge::pre(stream_, pack(x), pack(fn), pack(scale), pack(base),
                            pack(norm), pack(hidden), pack(alpha), pack(beta));
}
}  // namespace infini::ops
