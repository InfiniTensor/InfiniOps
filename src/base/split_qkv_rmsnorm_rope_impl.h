#pragma once
#include "operator.h"

namespace infini::ops {

// Split packed QKV, normalize Q/K and apply NeoX rotary embedding.
class SplitQkvRmsnormRopeImpl : public Operator<SplitQkvRmsnormRopeImpl> {
 public:
  static constexpr bool kAutomaticDefault = true;
  SplitQkvRmsnormRopeImpl(const Tensor packed, const Tensor q_weight,
                          const Tensor k_weight, const Tensor positions,
                          const Tensor table, float eps, Tensor q, Tensor k,
                          Tensor v) {}

  SplitQkvRmsnormRopeImpl(const Tensor packed, const Tensor table,
                          const Tensor positions, const Tensor q_weight,
                          const Tensor k_weight, const int64_t q_hidden_size,
                          const int64_t kv_hidden_size, const int64_t head_dim,
                          const double eps, const std::optional<Tensor> q_bias,
                          const std::optional<Tensor> k_bias, Tensor q,
                          Tensor k, Tensor v) {}
  virtual void operator()(const Tensor packed, const Tensor table,
                          const Tensor positions, const Tensor q_weight,
                          const Tensor k_weight, const int64_t q_hidden_size,
                          const int64_t kv_hidden_size, const int64_t head_dim,
                          const double eps, const std::optional<Tensor> q_bias,
                          const std::optional<Tensor> k_bias, Tensor q,
                          Tensor k, Tensor v) const = 0;

  virtual void operator()(const Tensor packed, const Tensor q_weight,
                          const Tensor k_weight, const Tensor positions,
                          const Tensor table, float eps, Tensor q, Tensor k,
                          Tensor v) const = 0;
};

}  // namespace infini::ops
