#ifndef INFINI_OPS_BASE_FLASH_ATTN_PAGED_MASKED_H_
#define INFINI_OPS_BASE_FLASH_ATTN_PAGED_MASKED_H_

#include "operator.h"

namespace infini::ops {

// Single-token decode over a fixed-width paged cache table. The Boolean
// device mask removes unused tokens from the captured context.
class FlashAttnPagedMasked : public Operator<FlashAttnPagedMasked> {
 public:
  static constexpr bool kAutomaticDefault = true;

  FlashAttnPagedMasked(const Tensor q, const Tensor key, const Tensor value,
                       const Tensor block_table, const Tensor mask,
                       double scale, Tensor out) {}

  virtual void operator()(const Tensor q, const Tensor key, const Tensor value,
                          const Tensor block_table, const Tensor mask,
                          double scale, Tensor out) const = 0;
};

}  // namespace infini::ops

#endif
