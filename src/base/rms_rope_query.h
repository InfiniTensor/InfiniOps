#pragma once
#include "operator.h"
namespace infini::ops {
class RmsRopeQuery : public Operator<RmsRopeQuery> {
 public:
  RmsRopeQuery(const Tensor input, const Tensor weight, const Tensor positions,
               const Tensor table, float eps, Tensor out) {}
  virtual void operator()(const Tensor input, const Tensor weight,
                          const Tensor positions, const Tensor table, float eps,
                          Tensor out) const = 0;
};
}  // namespace infini::ops
