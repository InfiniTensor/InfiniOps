#ifndef INFINI_OPS_BASE_MAP_DECODE_REQUEST_BLOCK_INDICES_H_
#define INFINI_OPS_BASE_MAP_DECODE_REQUEST_BLOCK_INDICES_H_

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "operator.h"

namespace infini::ops {

// DSA decode: map per-request selected blocks to global KV block ids.
class MapDecodeRequestBlockIndices
    : public Operator<MapDecodeRequestBlockIndices> {
 public:
  MapDecodeRequestBlockIndices(const Tensor req_id, const Tensor block_table,
                               const Tensor token_indices,
                               const int64_t block_size, Tensor output)
      : req_id_metadata_{req_id},
        block_table_metadata_{block_table},
        token_indices_metadata_{token_indices},
        output_metadata_{output},
        block_size_{block_size},
        device_index_{req_id.device().index()} {
    Validate(req_id, block_table, token_indices, block_size, output);
  }

  virtual void operator()(const Tensor req_id, const Tensor block_table,
                          const Tensor token_indices, const int64_t block_size,
                          Tensor output) const = 0;

 protected:
  void ValidateCallMetadata(const Tensor req_id, const Tensor block_table,
                            const Tensor token_indices,
                            const int64_t block_size, Tensor output) const {
    const std::equal_to<Tensor> same_metadata;
    assert(
        same_metadata(req_id_metadata_, req_id) &&
        same_metadata(block_table_metadata_, block_table) &&
        same_metadata(token_indices_metadata_, token_indices) &&
        same_metadata(output_metadata_, output) && block_size == block_size_ &&
        "`MapDecodeRequestBlockIndices` call metadata must match descriptor");
  }

  int device_index_{0};

  const Tensor req_id_metadata_;
  const Tensor block_table_metadata_;
  const Tensor token_indices_metadata_;
  Tensor output_metadata_;
  const int64_t block_size_{};

 private:
  void Validate(const Tensor req_id, const Tensor block_table,
                const Tensor token_indices, const int64_t block_size,
                Tensor output) const {
    assert((block_table.device() == req_id.device() &&
            token_indices.device() == req_id.device() &&
            output.device() == req_id.device()) &&
           "`MapDecodeRequestBlockIndices` requires all tensors on the same "
           "device");
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_BASE_MAP_DECODE_REQUEST_BLOCK_INDICES_H_
