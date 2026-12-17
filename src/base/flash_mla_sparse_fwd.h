#pragma once

#include "operator.h"

namespace infini::ops {

// FlashMLA sparse forward. Indices address the packed KV rows for each
// query and KV head. The output uses the first d_v components of each KV
// vector as values. Max logits and natural-log LSE exclude the optional sink.
class FlashMlaSparseFwd : public Operator<FlashMlaSparseFwd> {
 public:
  FlashMlaSparseFwd(Tensor q, Tensor kv, Tensor indices,
                    std::optional<Tensor> attn_sink,
                    std::optional<Tensor> topk_length, double sm_scale,
                    int64_t d_v, Tensor out, Tensor max_logits, Tensor lse) {}

  virtual void operator()(Tensor q, Tensor kv, Tensor indices,
                          std::optional<Tensor> attn_sink,
                          std::optional<Tensor> topk_length, double sm_scale,
                          int64_t d_v, Tensor out, Tensor max_logits,
                          Tensor lse) const = 0;
};

}  // namespace infini::ops
