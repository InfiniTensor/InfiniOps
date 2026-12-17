#ifndef INFINI_OPS_BASE_FP8_MQA_QUERY_INFINILM_H_
#define INFINI_OPS_BASE_FP8_MQA_QUERY_INFINILM_H_

#include "operator.h"

namespace infini::ops {

// Interleaved RoPE on the last columns, per-head FP8 quantization and
// scaled BF16 head projections. Each sequence may have trailing zero rows.
class Fp8MqaQueryInfinilm : public Operator<Fp8MqaQueryInfinilm> {
 public:
  Fp8MqaQueryInfinilm(const Tensor input, const Tensor positions,
                      const Tensor cache, const Tensor projection,
                      const Tensor factors, const int64_t batch, Tensor query,
                      Tensor weights) {
    assert(input.ndim() == 3 && input.size(2) == 128);
    assert(input.dtype() == DataType::kBFloat16 && input.IsContiguous());
    assert(positions.dtype() == DataType::kInt64 &&
           positions.numel() == input.size(0));
    assert(cache.ndim() == 2 && cache.dtype() == DataType::kFloat32 &&
           cache.size(1) <= 128 && cache.size(1) % 2 == 0);
    assert((projection.shape() == Tensor::Shape{input.size(0), input.size(1)}));
    assert(projection.dtype() == DataType::kFloat32 &&
           projection.stride(1) == 1);
    assert(factors.numel() == 2 && factors.dtype() == DataType::kFloat32);
    assert(batch > 0 && input.size(0) % batch == 0 &&
           query.size(0) % batch == 0);
    assert(query.ndim() == 3 && query.dtype() == DataType::kUInt8 &&
           query.size(0) >= input.size(0) && query.size(1) == input.size(1) &&
           query.size(2) == 128);
    assert((weights.shape() == Tensor::Shape{query.size(0), input.size(1)}));
    assert(weights.dtype() == DataType::kFloat32 &&
           projection.device() == input.device());
    for (const auto t : {positions, cache, factors, query, weights})
      assert(t.device() == input.device() && t.IsContiguous());
  }

  virtual void operator()(const Tensor input, const Tensor positions,
                          const Tensor cache, const Tensor projection,
                          const Tensor factors, const int64_t batch,
                          Tensor query, Tensor weights) const = 0;
};

}  // namespace infini::ops
#endif
