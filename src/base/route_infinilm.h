#pragma once
#include "operator.h"

namespace infini::ops {
class RouteInfinilm : public Operator<RouteInfinilm> {
 public:
  RouteInfinilm(const Tensor logits, const std::optional<Tensor> bias,
                const std::optional<Tensor> tokens,
                const std::optional<Tensor> hash, double scale, Tensor weights,
                Tensor indices) {}
  virtual void operator()(const Tensor logits, const std::optional<Tensor> bias,
                          const std::optional<Tensor> tokens,
                          const std::optional<Tensor> hash, double scale,
                          Tensor weights, Tensor indices) const = 0;
};
}  // namespace infini::ops
