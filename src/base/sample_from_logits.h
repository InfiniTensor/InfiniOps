#ifndef INFINI_OPS_BASE_SAMPLE_FROM_LOGITS_H_
#define INFINI_OPS_BASE_SAMPLE_FROM_LOGITS_H_

#include <cassert>
#include <cstdint>
#include <optional>

#include "data_type.h"
#include "operator.h"
#include "tensor.h"

namespace infini::ops {

// Custom inverse-CDF sampler. Unlike TopKTopPSamplingFromLogits, randomness
// is supplied by the caller, independently for each output row.
// Host vectors [B]: top_k (I32, -1 = all), top_p, temperatures, uniforms
// (F32, uniforms in [0,1)), and optional indices (I64) into logits [N,V].
// Device outputs: out I64[B], optional scores F32[B,3+K] containing selected
// logprob before and after filtering, support size and K unfiltered top
// logprobs, and candidate_ids I32[B,K] when K > 0.
class SampleFromLogits : public Operator<SampleFromLogits> {
 public:
  SampleFromLogits(const Tensor logits, const Tensor top_k, const Tensor top_p,
                   const Tensor temperatures, const Tensor uniforms,
                   const std::optional<Tensor> indices, Tensor out,
                   std::optional<Tensor> scores,
                   std::optional<Tensor> candidate_ids) {
    assert(supports(logits, top_k, top_p, temperatures, uniforms, indices, out,
                    scores, candidate_ids) &&
           "Invalid sampling metadata.");
  }

  static bool supports(const Tensor logits, const Tensor top_k,
                       const Tensor top_p, const Tensor temperatures,
                       const Tensor uniforms,
                       const std::optional<Tensor> indices, Tensor out,
                       std::optional<Tensor> scores,
                       std::optional<Tensor> candidate_ids) {
    const auto dtype = logits.dtype();
    if (logits.ndim() != 2 || !logits.size(0) || !logits.size(1) ||
        !logits.IsContiguous() ||
        (dtype != DataType::kFloat32 && dtype != DataType::kFloat16 &&
         dtype != DataType::kBFloat16) ||
        out.device() != logits.device() || out.ndim() != 1 ||
        out.dtype() != DataType::kInt64 || !out.IsContiguous() ||
        !out.size(0)) {
      return false;
    }
    const auto batch = out.size(0);
    auto vector = [batch](const Tensor t, DataType type) {
      return t.device().type() == Device::Type::kCpu && t.ndim() == 1 &&
             t.size(0) == batch && t.dtype() == type && t.IsContiguous();
    };
    if (!vector(top_k, DataType::kInt32) ||
        !vector(top_p, DataType::kFloat32) ||
        !vector(temperatures, DataType::kFloat32) ||
        !vector(uniforms, DataType::kFloat32) ||
        (indices ? !vector(*indices, DataType::kInt64)
                 : logits.size(0) != batch))
      return false;
    auto matrix = [&](const Tensor t, DataType type) {
      return t.device() == logits.device() && t.ndim() == 2 &&
             t.size(0) == batch && t.dtype() == type && t.IsContiguous();
    };
    if (!scores) return !candidate_ids;
    if (!matrix(*scores, DataType::kFloat32) || scores->size(1) < 3)
      return false;
    const auto k = scores->size(1) - 3;
    if (!k) return !candidate_ids;
    return k <= logits.size(1) && candidate_ids &&
           matrix(*candidate_ids, DataType::kInt32) &&
           candidate_ids->size(1) == k;
  }

  virtual void operator()(const Tensor logits, const Tensor top_k,
                          const Tensor top_p, const Tensor temperatures,
                          const Tensor uniforms,
                          const std::optional<Tensor> indices, Tensor out,
                          std::optional<Tensor> scores,
                          std::optional<Tensor> candidate_ids) const = 0;
};

}  // namespace infini::ops
#endif  // INFINI_OPS_BASE_SAMPLE_FROM_LOGITS_H_
