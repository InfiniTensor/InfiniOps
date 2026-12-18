#pragma once
#include "operator.h"

namespace infini::ops {
// Stage hidden rows at unique live slots. A zero-row group only updates the
// cache. Otherwise materialize the compressor windows described by sources.
class DeepseekV4StageCompression : public Operator<DeepseekV4StageCompression> {
 public:
  DeepseekV4StageCompression(Tensor input, Tensor slots, Tensor sources,
                             Tensor cache, Tensor group, Tensor remap,
                             Tensor destinations) {}
  virtual void operator()(Tensor input, Tensor slots, Tensor sources,
                          Tensor cache, Tensor group, Tensor remap,
                          Tensor destinations) const = 0;
};
}  // namespace infini::ops
