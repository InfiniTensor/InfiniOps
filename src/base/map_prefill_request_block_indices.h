#ifndef INFINI_OPS_BASE_MAP_PREFILL_REQUEST_BLOCK_INDICES_H_
#define INFINI_OPS_BASE_MAP_PREFILL_REQUEST_BLOCK_INDICES_H_

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "operator.h"

namespace infini::ops {

// DSA prefill: map per-request selected blocks to global KV block ids.
class MapPrefillRequestBlockIndices
    : public Operator<MapPrefillRequestBlockIndices> {
 public:
  MapPrefillRequestBlockIndices(
      const Tensor req_id, const Tensor block_table, const Tensor token_indices,
      const int64_t block_size, const bool has_prefill_workspace,
      std::optional<Tensor> prefill_workspace_request_ids,
      std::optional<Tensor> prefill_workspace_starts, Tensor output)
      : req_id_metadata_{req_id},
        block_table_metadata_{block_table},
        token_indices_metadata_{token_indices},
        prefill_workspace_request_ids_metadata_{prefill_workspace_request_ids},
        prefill_workspace_starts_metadata_{prefill_workspace_starts},
        output_metadata_{output},
        block_size_{block_size},
        has_prefill_workspace_{has_prefill_workspace},
        device_index_{req_id.device().index()} {
    Validate(req_id, block_table, token_indices, block_size,
             has_prefill_workspace, prefill_workspace_request_ids,
             prefill_workspace_starts, output);
  }

  virtual void operator()(const Tensor req_id, const Tensor block_table,
                          const Tensor token_indices, const int64_t block_size,
                          const bool has_prefill_workspace,
                          std::optional<Tensor> prefill_workspace_request_ids,
                          std::optional<Tensor> prefill_workspace_starts,
                          Tensor output) const = 0;

 protected:
  void ValidateCallMetadata(const Tensor req_id, const Tensor block_table,
                            const Tensor token_indices,
                            const int64_t block_size,
                            const bool has_prefill_workspace,
                            std::optional<Tensor> prefill_workspace_request_ids,
                            std::optional<Tensor> prefill_workspace_starts,
                            Tensor output) const {
    const std::equal_to<Tensor> same_metadata;
    const auto same_optional = [&](const auto& lhs, const auto& rhs) {
      return lhs.has_value() == rhs.has_value() &&
             (!lhs || same_metadata(*lhs, *rhs));
    };
    assert(
        same_metadata(req_id_metadata_, req_id) &&
        same_metadata(block_table_metadata_, block_table) &&
        same_metadata(token_indices_metadata_, token_indices) &&
        same_optional(prefill_workspace_request_ids_metadata_,
                      prefill_workspace_request_ids) &&
        same_optional(prefill_workspace_starts_metadata_,
                      prefill_workspace_starts) &&
        same_metadata(output_metadata_, output) && block_size == block_size_ &&
        has_prefill_workspace == has_prefill_workspace_ &&
        "`MapPrefillRequestBlockIndices` call metadata must match descriptor");
  }

  int device_index_{0};

  const Tensor req_id_metadata_;
  const Tensor block_table_metadata_;
  const Tensor token_indices_metadata_;
  std::optional<Tensor> prefill_workspace_request_ids_metadata_;
  std::optional<Tensor> prefill_workspace_starts_metadata_;
  Tensor output_metadata_;
  const int64_t block_size_{};
  const bool has_prefill_workspace_{};

 private:
  void Validate(const Tensor req_id, const Tensor block_table,
                const Tensor token_indices, const int64_t block_size,
                const bool has_prefill_workspace,
                std::optional<Tensor> prefill_workspace_request_ids,
                std::optional<Tensor> prefill_workspace_starts,
                Tensor output) const {
    assert((block_table.device() == req_id.device() &&
            token_indices.device() == req_id.device() &&
            (!prefill_workspace_request_ids ||
             prefill_workspace_request_ids->device() == req_id.device()) &&
            (!prefill_workspace_starts ||
             prefill_workspace_starts->device() == req_id.device()) &&
            output.device() == req_id.device()) &&
           "`MapPrefillRequestBlockIndices` requires all tensors on the same "
           "device");
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_MAP_PREFILL_REQUEST_BLOCK_INDICES_H_
