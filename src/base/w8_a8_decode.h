#ifndef INFINI_OPS_BASE_W8_A8_DECODE_H_
#define INFINI_OPS_BASE_W8_A8_DECODE_H_

#include "operator.h"

namespace infini::ops {

// One BF16 row [1,K] times signed INT8 weights [N,K] with FP32 scales
// [N,1]. Match dynamic BF16 PerChannelQuantI8 followed by ordered I8Gemm.
class W8A8Decode : public Operator<W8A8Decode> {
 public:
  static constexpr bool kAutomaticDefault = true;
  W8A8Decode(Tensor out, const Tensor x, const Tensor weight,
             const Tensor scale) {}
  virtual void operator()(Tensor out, const Tensor x, const Tensor weight,
                          const Tensor scale) const = 0;
};

}  // namespace infini::ops

#endif
