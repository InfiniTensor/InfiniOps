#pragma once

#include "operator.h"

namespace infini::ops {

// Paginated compressor metadata. slot_mapping addresses emitted KV rows.
// state_block_table expands the raw KV pages into bounded compressor rings.
class BuildCompressedSlotMapping : public Operator<BuildCompressedSlotMapping> {
 public:
  BuildCompressedSlotMapping(Tensor positions, Tensor block_table,
                             std::optional<Tensor> query_start_loc,
                             int64_t num_pages, int64_t page_size,
                             int64_t compress_ratio, Tensor slot_mapping,
                             Tensor state_block_table) {}

  virtual void operator()(Tensor positions, Tensor block_table,
                          std::optional<Tensor> query_start_loc,
                          int64_t num_pages, int64_t page_size,
                          int64_t compress_ratio, Tensor slot_mapping,
                          Tensor state_block_table) const = 0;
};

}  // namespace infini::ops
