#ifndef INFINI_OPS_BASE_MHC_POST_H_
#define INFINI_OPS_BASE_MHC_POST_H_

#include "common/mhc.h"
#include "operator.h"

namespace infini::ops {

class MhcPost : public Operator<MhcPost> {
 public:
  MhcPost(const Tensor input, const Tensor residual, const Tensor post,
          const Tensor comb, Tensor out) {
    assert(input.ndim() == 2 && input.size(1) &&
           "`MhcPost` requires input [T,D].");
    const auto t = input.size(0), d = input.size(1);
    const auto dev = input.device();
    using mhc_detail::CheckTensor;
    CheckTensor(input, DataType::kBFloat16, {t, d}, dev);
    CheckTensor(residual, DataType::kBFloat16, {t, 4, d}, dev);
    CheckTensor(post, DataType::kFloat32, {t, 4}, dev);
    CheckTensor(comb, DataType::kFloat32, {t, 4, 4}, dev);
    CheckTensor(out, DataType::kBFloat16, {t, 4, d}, dev);
    mhc_detail::CheckDisjoint(out, {input, residual, post, comb});
  }

  virtual void operator()(const Tensor input, const Tensor residual,
                          const Tensor post, const Tensor comb,
                          Tensor out) const = 0;
};

}  // namespace infini::ops
#endif
