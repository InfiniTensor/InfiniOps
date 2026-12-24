#pragma once

#include <algorithm>
#include "base/prepare_qsa_gbsa_inputs.h"
#include "native/ascend/common.h"
#ifdef INFINI_HAS_CUSTOM_KERNELS
#include "aclrtlaunch_prepare_qsa_gbsa_inputs.h"
#endif

namespace infini::ops {

template <>
class Operator<PrepareQsaGbsaInputs, Device::Type::kAscend> : public PrepareQsaGbsaInputs {
 public:
  using PrepareQsaGbsaInputs::PrepareQsaGbsaInputs;

  bool capture_safe() const override { return true; }

  void operator()(const Tensor compact_indices, const Tensor logical_positions,
                 const Tensor seq_lens, const Tensor token_to_req, const Tensor block_table,
                 const int64_t num_kv_heads, const std::optional<Tensor> query_start_loc,
                 const bool sort_complete_groups, Tensor sparse_idx, Tensor sparse_count,
                 Tensor visible, Tensor cu_query, Tensor row_table) const override {
#ifdef INFINI_HAS_CUSTOM_KERNELS
    auto ptr = [](const Tensor& t) { return const_cast<void*>(t.data()); };
    auto stream = static_cast<aclrtStream>(stream_);
    auto status = aclrtlaunch_prepare_qsa_gbsa_inputs(
        std::min<size_t>(48, 1 + compact_indices.size(0) / 16), stream,
        ptr(compact_indices), ptr(logical_positions), ptr(seq_lens), ptr(token_to_req),
        ptr(block_table), ptr(query_start_loc ? *query_start_loc : cu_query),
        ptr(sparse_idx), ptr(sparse_count), ptr(visible), ptr(cu_query), ptr(row_table),
        num_kv_heads, compact_indices.size(0), compact_indices.size(1) - 3,
        seq_lens.numel(), block_table.size(1), logical_positions.element_size(),
        seq_lens.element_size(), token_to_req.element_size(), block_table.element_size(),
        cu_query.element_size(), query_start_loc.has_value(), sort_complete_groups);
    if (status != ACL_SUCCESS) throw std::runtime_error("prepare_qsa_gbsa_inputs launch failed");
#else
    throw std::runtime_error("prepare_qsa_gbsa_inputs requires AscendC kernels");
#endif
  }
};

}  // namespace infini::ops
