#ifndef INFINI_OPS_BASE_ROUTE_QUANT_INFINILM_H_
#define INFINI_OPS_BASE_ROUTE_QUANT_INFINILM_H_

#include "operator.h"

namespace infini::ops {
// The dense expert gate and the existing 128-element FP8 activation groups
// consume independent inputs. Each output uses disjoint caller storage.
class RouteQuantInfinilm : public Operator<RouteQuantInfinilm> {
 public:
  RouteQuantInfinilm(const Tensor logits, const Tensor bias, const Tensor input,
                     float scale, Tensor weights, Tensor indices, Tensor bytes,
                     Tensor scales) {
    if (input.ndim() != 2 || input.size(1) != 4096 || input.size(0) > 80 ||
        input.dtype() != DataType::kBFloat16)
      throw std::invalid_argument("invalid decode activation");
    const auto n = input.size(0);
    if (logits.shape() != Tensor::Shape{n, 256} ||
        bias.shape() != Tensor::Shape{256} ||
        weights.shape() != Tensor::Shape{n, 6} ||
        indices.shape() != weights.shape() || bytes.shape() != input.shape() ||
        scales.shape() != Tensor::Shape{n, 32} ||
        bytes.dtype() != DataType::kUInt8 ||
        indices.dtype() != DataType::kInt32)
      throw std::invalid_argument("invalid route or activation output");
    for (const auto t : {logits, bias, weights, scales})
      if (t.dtype() != DataType::kFloat32)
        throw std::invalid_argument("routing and scale tensors require FP32");
    for (const auto t : {logits, bias, input, weights, indices, bytes, scales})
      if (t.device() != input.device() || !t.IsContiguous())
        throw std::invalid_argument("invalid route storage");
  }
  virtual void operator()(const Tensor logits, const Tensor bias,
                          const Tensor input, float scale, Tensor weights,
                          Tensor indices, Tensor bytes,
                          Tensor scales) const = 0;
};
}  // namespace infini::ops
#endif
