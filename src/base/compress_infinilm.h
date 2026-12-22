#ifndef INFINI_OPS_BASE_COMPRESS_INFINILM_H_
#define INFINI_OPS_BASE_COMPRESS_INFINILM_H_

#include "operator.h"

namespace infini::ops {

// sources encodes input rows (>=0), old state rows (-2-row), or padding (-1).
// C4 has 8 sources ordered previous group then current group. C128 has 128.
// C4 APE can be the prepared [8, dim] or raw checkpoint [4, 2 * dim].
// An all-padding output row is zero. state_slots uses unique nonnegative
// destinations, or -1. Pooling observes the state from before the launch.
// Hygon FP32 C128 accepts sources [0,128] and out [0,512] for a 2–4 row
// projection to update state without pooling.
class CompressInfinilm : public Operator<CompressInfinilm> {
 public:
  CompressInfinilm(const Tensor projection, const Tensor ape,
                   const Tensor sources, const Tensor state_slots, Tensor state,
                   Tensor out) {
    (void)projection;
    (void)ape;
    (void)sources;
    (void)state_slots;
    (void)state;
    (void)out;
  }

  virtual void operator()(const Tensor projection, const Tensor ape,
                          const Tensor sources, const Tensor state_slots,
                          Tensor state, Tensor out) const = 0;
};

}  // namespace infini::ops

#endif
