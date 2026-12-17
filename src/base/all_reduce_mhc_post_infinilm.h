#ifndef INFINI_OPS_BASE_ALL_REDUCE_MHC_POST_INFINILM_H_
#define INFINI_OPS_BASE_ALL_REDUCE_MHC_POST_INFINILM_H_

#include "operator.h"

namespace infini::ops {
// Internal TP operator. One independent, zero-initialized signal workspace
// per rank, retained for the entire graph lifetime. The process-local group
// must have atomic peer access enabled before recording. Ordered sum is
// rounded to BF16 before the four residual streams are mixed.
class AllReduceMhcPostInfinilm : public Operator<AllReduceMhcPostInfinilm> {
 public:
  static constexpr size_t kSignalWords = 3 * 32 * 8;
  AllReduceMhcPostInfinilm(const Tensor x, const Tensor residual,
                           const Tensor post, const Tensor comb,
                           Tensor signals, const int64_t group_id,
                           const int64_t rank, Tensor out) {}
  virtual void operator()(const Tensor x, const Tensor residual,
                          const Tensor post, const Tensor comb,
                          Tensor signals, const int64_t group_id,
                          const int64_t rank, Tensor out) const = 0;
};
}  // namespace infini::ops
#endif
