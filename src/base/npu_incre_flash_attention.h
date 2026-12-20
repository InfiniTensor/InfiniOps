#ifndef INFINI_OPS_BASE_NPU_INCRE_FLASH_ATTENTION_H_
#define INFINI_OPS_BASE_NPU_INCRE_FLASH_ATTENTION_H_

#include "operator.h"

namespace infini::ops {

// Single-token decode over a fixed-width paged cache table. The Boolean
// device mask removes unused tokens from the captured context.
class NpuIncreFlashAttention : public Operator<NpuIncreFlashAttention> {
 public:
  static constexpr bool kAutomaticDefault = true;

  NpuIncreFlashAttention(const Tensor q, const Tensor key, const Tensor value,
                         const Tensor pages, const Tensor mask, double scale,
                         Tensor out) {}

  NpuIncreFlashAttention(
      const Tensor query, const Tensor key, const Tensor value,
      const std::optional<Tensor> padding_mask,
      const std::optional<Tensor> atten_mask,
      const std::optional<Tensor> pse_shift,
      const std::optional<std::vector<int64_t>> actual_seq_lengths,
      const std::optional<Tensor> antiquant_scale,
      const std::optional<Tensor> antiquant_offset,
      const std::optional<Tensor> block_table,
      const std::optional<Tensor> dequant_scale1,
      const std::optional<Tensor> quant_scale1,
      const std::optional<Tensor> dequant_scale2,
      const std::optional<Tensor> quant_scale2,
      const std::optional<Tensor> quant_offset2,
      const std::optional<Tensor> kv_padding_size, const int64_t num_heads,
      const double scale_value, const std::string input_layout,
      const int64_t num_key_value_heads, const int64_t block_size,
      const int64_t inner_precise, Tensor out) {}
  virtual void operator()(
      const Tensor query, const Tensor key, const Tensor value,
      const std::optional<Tensor> padding_mask,
      const std::optional<Tensor> atten_mask,
      const std::optional<Tensor> pse_shift,
      const std::optional<std::vector<int64_t>> actual_seq_lengths,
      const std::optional<Tensor> antiquant_scale,
      const std::optional<Tensor> antiquant_offset,
      const std::optional<Tensor> block_table,
      const std::optional<Tensor> dequant_scale1,
      const std::optional<Tensor> quant_scale1,
      const std::optional<Tensor> dequant_scale2,
      const std::optional<Tensor> quant_scale2,
      const std::optional<Tensor> quant_offset2,
      const std::optional<Tensor> kv_padding_size, const int64_t num_heads,
      const double scale_value, const std::string input_layout,
      const int64_t num_key_value_heads, const int64_t block_size,
      const int64_t inner_precise, Tensor out) const = 0;

  virtual void operator()(const Tensor q, const Tensor key, const Tensor value,
                          const Tensor pages, const Tensor mask, double scale,
                          Tensor out) const = 0;
};

}  // namespace infini::ops

#endif
