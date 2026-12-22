#pragma once
#include "operator.h"

namespace infini::ops {
class DsparkUpdate : public Operator<DsparkUpdate> {
 public:
  DsparkUpdate(const Tensor features, const Tensor pos, const Tensor table,
               const std::vector<Tensor> weights,
               const std::vector<Tensor> accepted,
               const std::vector<Tensor> windows) {}
  virtual void operator()(const Tensor features, const Tensor pos,
                          const Tensor table, const std::vector<Tensor> weights,
                          const std::vector<Tensor> accepted,
                          const std::vector<Tensor> windows) const = 0;
};
}  // namespace infini::ops
