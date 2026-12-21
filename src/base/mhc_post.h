#ifndef INFINI_OPS_BASE_MHC_POST_H_
#define INFINI_OPS_BASE_MHC_POST_H_

#include "operator.h"

namespace infini::ops {

// Mix the sublayer output and residual back into four residual streams.
class MhcPost : public Operator<MhcPost> {
 public:
  MhcPost(const Tensor x, const Tensor residual, const Tensor post_layer_mix,
          const Tensor comb_res_mix, Tensor out) {}
  virtual void operator()(const Tensor x, const Tensor residual,
                          const Tensor post_layer_mix,
                          const Tensor comb_res_mix, Tensor out) const = 0;
};
}  // namespace infini::ops
#endif
