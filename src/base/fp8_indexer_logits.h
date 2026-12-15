#ifndef INFINI_OPS_BASE_FP8_INDEXER_LOGITS_H_
#define INFINI_OPS_BASE_FP8_INDEXER_LOGITS_H_

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "operator.h"

namespace infini::ops {

// DSA indexer logits: for each query token compute the ReLU'd,
//   scale-weighted FP8 dot product against every cached indexer key block.
//   q_fp8 `[tokens, heads, 128]` E4M3 bits; kv_cache `[blocks, 64, 132]`
//   (keys + fp32 scale); logits `[tokens, max_context_len]`.
class Fp8IndexerLogits : public Operator<Fp8IndexerLogits> {
 public:
  Fp8IndexerLogits(const Tensor q_fp8, const Tensor kv_cache,
                   const Tensor block_tables, const Tensor weights_fp32,
                   const Tensor positions, const Tensor request_ids,
                   Tensor logits)
      : q_fp8_metadata_{q_fp8},
        kv_cache_metadata_{kv_cache},
        block_tables_metadata_{block_tables},
        weights_fp32_metadata_{weights_fp32},
        positions_metadata_{positions},
        request_ids_metadata_{request_ids},
        logits_metadata_{logits},
        device_index_{q_fp8.device().index()} {
    Validate(q_fp8, kv_cache, block_tables, weights_fp32, positions,
             request_ids, logits);
  }

  virtual void operator()(const Tensor q_fp8, const Tensor kv_cache,
                          const Tensor block_tables, const Tensor weights_fp32,
                          const Tensor positions, const Tensor request_ids,
                          Tensor logits) const = 0;

 protected:
  void ValidateCallMetadata(const Tensor q_fp8, const Tensor kv_cache,
                            const Tensor block_tables,
                            const Tensor weights_fp32, const Tensor positions,
                            const Tensor request_ids, Tensor logits) const {
    const std::equal_to<Tensor> same_metadata;
    assert(same_metadata(q_fp8_metadata_, q_fp8) &&
           same_metadata(kv_cache_metadata_, kv_cache) &&
           same_metadata(block_tables_metadata_, block_tables) &&
           same_metadata(weights_fp32_metadata_, weights_fp32) &&
           same_metadata(positions_metadata_, positions) &&
           same_metadata(request_ids_metadata_, request_ids) &&
           same_metadata(logits_metadata_, logits) &&
           "`Fp8IndexerLogits` call metadata must match descriptor");
  }

  int device_index_{0};

  const Tensor q_fp8_metadata_;
  const Tensor kv_cache_metadata_;
  const Tensor block_tables_metadata_;
  const Tensor weights_fp32_metadata_;
  const Tensor positions_metadata_;
  const Tensor request_ids_metadata_;
  Tensor logits_metadata_;

 private:
  void Validate(const Tensor q_fp8, const Tensor kv_cache,
                const Tensor block_tables, const Tensor weights_fp32,
                const Tensor positions, const Tensor request_ids,
                Tensor logits) const {
    assert(q_fp8.ndim() == 3 && q_fp8.dtype() == DataType::kUInt8 &&
           q_fp8.IsContiguous() &&
           "Fp8IndexerLogits requires contiguous uint8 q_fp8 [tokens, heads, "
           "128]");
    assert(
        kv_cache.ndim() == 3 && kv_cache.dtype() == DataType::kUInt8 &&
        kv_cache.IsContiguous() && kv_cache.size(1) == 64 &&
        kv_cache.size(2) == q_fp8.size(2) + sizeof(float) &&
        "Fp8IndexerLogits requires uint8 kv_cache [blocks, 64, head_dim + 4]");
    assert(
        block_tables.ndim() == 2 && block_tables.dtype() == DataType::kInt32 &&
        block_tables.IsContiguous() &&
        "Fp8IndexerLogits requires int32 block_tables [requests, max_blocks]");
    assert(weights_fp32.ndim() == 2 && weights_fp32.size(0) == q_fp8.size(0) &&
           weights_fp32.size(1) == q_fp8.size(1) &&
           weights_fp32.dtype() == DataType::kFloat32 &&
           weights_fp32.IsContiguous() &&
           "Fp8IndexerLogits requires weights_fp32 [tokens, heads]");
    assert(positions.numel() == q_fp8.size(0) &&
           positions.dtype() == DataType::kInt64 &&
           request_ids.numel() == q_fp8.size(0) &&
           request_ids.dtype() == DataType::kInt32 &&
           "Fp8IndexerLogits requires positions/request_ids [tokens]");
    assert(
        logits.ndim() == 2 && logits.size(0) == q_fp8.size(0) &&
        logits.dtype() == DataType::kFloat32 && logits.IsContiguous() &&
        "Fp8IndexerLogits requires float32 logits [tokens, max_context_len]");
    assert((kv_cache.device() == q_fp8.device() &&
            block_tables.device() == q_fp8.device() &&
            weights_fp32.device() == q_fp8.device() &&
            positions.device() == q_fp8.device() &&
            request_ids.device() == q_fp8.device() &&
            logits.device() == q_fp8.device()) &&
           "`Fp8IndexerLogits` requires all tensors on the same device");
  }
};

}  // namespace infini::ops

#endif
