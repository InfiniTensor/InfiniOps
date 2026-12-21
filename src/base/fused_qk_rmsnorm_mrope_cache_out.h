#pragma once
#define INFINI_OPS_HAS_FUSED_QK_RMSNORM_MROPE_CACHE_OUT 1

#include "operator.h"

namespace infini::ops {
// vllm_musa.jit_kernel.csrc.norm.fused_qk_rmsnorm_mrope_cache_out.
// Keep input tensors before attributes and all four writable outputs last.
// See docs/moore-qwen3.md for the supported subset and aliasing rules.
class FusedQkRmsnormMropeCacheOut
    : public Operator<FusedQkRmsnormMropeCacheOut> {
 public:
  static constexpr bool kAutomaticDefault = true;
  FusedQkRmsnormMropeCacheOut(const Tensor q, const Tensor k, const Tensor v,
                              const Tensor q_weight, const Tensor k_weight,
                              const Tensor positions,
                              const Tensor cos_sin_cache,
                              const Tensor slot_mapping, bool is_neox,
                              int64_t mrope_section_t, int64_t mrope_section_h,
                              int64_t mrope_section_w, bool is_interleaved,
                              float eps, bool gemma, Tensor q_out, Tensor k_out,
                              Tensor key_cache, Tensor value_cache) {}
  virtual void operator()(const Tensor q, const Tensor k, const Tensor v,
                          const Tensor q_weight, const Tensor k_weight,
                          const Tensor positions, const Tensor cos_sin_cache,
                          const Tensor slot_mapping, bool is_neox,
                          int64_t mrope_section_t, int64_t mrope_section_h,
                          int64_t mrope_section_w, bool is_interleaved,
                          float eps, bool gemma, Tensor q_out, Tensor k_out,
                          Tensor key_cache, Tensor value_cache) const = 0;
};
}  // namespace infini::ops
