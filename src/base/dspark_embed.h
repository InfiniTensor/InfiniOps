#pragma once
#include "operator.h"

namespace infini::ops {
class DsparkEmbed : public Operator<DsparkEmbed> {
 public:
  DsparkEmbed(const Tensor ids, const Tensor weight, Tensor hidden) {}
  virtual void operator()(const Tensor ids, const Tensor weight,
                          Tensor hidden) const = 0;
};
}  // namespace infini::ops
