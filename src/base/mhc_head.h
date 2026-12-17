#ifndef INFINI_OPS_BASE_MHC_HEAD_H_
#define INFINI_OPS_BASE_MHC_HEAD_H_

#include "common/mhc.h"
#include "operator.h"

namespace infini::ops {

class MhcHead : public Operator<MhcHead> {
 public:
  MhcHead(const Tensor input, const Tensor fn, const Tensor scale,
          const Tensor base, const double norm_eps, const double hc_eps,
          Tensor out) {
    assert(input.ndim() == 3 && input.size(1) == 4 && input.size(2) &&
           norm_eps > 0 && hc_eps > 0 &&
           "`MhcHead` requires [T,4,D] and positive eps.");
    const auto t = input.size(0), d = input.size(2);
    const auto dev = input.device();
    using mhc_detail::CheckTensor;
    CheckTensor(input, DataType::kBFloat16, {t, 4, d}, dev);
    CheckTensor(fn, DataType::kFloat32, {4, 4 * d}, dev);
    CheckTensor(scale, DataType::kFloat32, {1}, dev);
    CheckTensor(base, DataType::kFloat32, {4}, dev);
    CheckTensor(out, DataType::kBFloat16, {t, d}, dev);
    mhc_detail::CheckDisjoint(out, {input, fn, scale, base});
  }

  virtual void operator()(const Tensor input, const Tensor fn,
                          const Tensor scale, const Tensor base,
                          const double norm_eps, const double hc_eps,
                          Tensor out) const = 0;
};

}  // namespace infini::ops
#endif
