#pragma once

#include "operator.h"

namespace infini::ops {

// Paged variant of vLLM's combination of compressed top-k and sliding
// window indices. The sparse KV view places compressed pages after SWA pages.
class CombineTopkSwaIndices : public Operator<CombineTopkSwaIndices> {
 public:
  CombineTopkSwaIndices(Tensor positions, std::optional<Tensor> topk_indices,
                        std::optional<Tensor> query_start_loc,
                        Tensor block_table, int64_t num_pages,
                        int64_t page_size, int64_t window_size,
                        int64_t compress_ratio, Tensor combined_indices,
                        Tensor combined_lens, Tensor compressed_slot_mapping) {}

  virtual void operator()(Tensor positions, std::optional<Tensor> topk_indices,
                          std::optional<Tensor> query_start_loc,
                          Tensor block_table, int64_t num_pages,
                          int64_t page_size, int64_t window_size,
                          int64_t compress_ratio, Tensor combined_indices,
                          Tensor combined_lens,
                          Tensor compressed_slot_mapping) const = 0;
};

}  // namespace infini::ops
