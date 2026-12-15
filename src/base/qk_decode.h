#pragma once
#include "operator.h"

namespace infini::ops {

// Split packed QKV, normalize Q/K and apply NeoX rotary embedding.
class QkDecode : public Operator<QkDecode> {
 public:
  static constexpr bool kAutomaticDefault = true;
  QkDecode(const Tensor packed, const Tensor q_weight, const Tensor k_weight,
           const Tensor positions, const Tensor table, float eps, Tensor q,
           Tensor k, Tensor v) {}
  virtual void operator()(const Tensor packed, const Tensor q_weight,
                          const Tensor k_weight, const Tensor positions,
                          const Tensor table, float eps, Tensor q, Tensor k,
                          Tensor v) const = 0;
};

}  // namespace infini::ops
