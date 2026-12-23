#ifndef INFINI_OPS_BASE_FP8_SPARSE_MLA_H_
#define INFINI_OPS_BASE_FP8_SPARSE_MLA_H_

#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "operator.h"

namespace infini::ops {

// Flash-decode sparse MLA attention over the FP8 MLA cache: query
//   `[tokens, heads, 576]` (512 latent + 64 RoPE), kv_cache `[tokens_total, 1,
//   656]` (E4M3 latent, 4 fp32 group scales, bf16 RoPE), `indices [tokens, 1,
//   topk]`. Two-kernel split-K with a workspace; matches the DeepSeek V3.2 /
//   FlashMLA sparse decode semantics.
class Fp8SparseMla : public Operator<Fp8SparseMla> {
 public:
  Fp8SparseMla(const Tensor query, const Tensor kv_cache, const Tensor indices,
               const Tensor topk_lens, const double scale, Tensor output)
      : query_metadata_{query},
        kv_cache_metadata_{kv_cache},
        indices_metadata_{indices},
        topk_lens_metadata_{topk_lens},
        scale_{scale},
        output_metadata_{output},
        device_index_{query.device().index()} {
    num_tokens_ = query.size(0);
    num_heads_ = query.size(1);
    num_cache_tokens_ = kv_cache.size(0);
    topk_ = indices.size(2);
    groups_ = (topk_ + kGroupSize - 1) / kGroupSize;
    Validate(query, kv_cache, indices, topk_lens, scale, output);
  }

  virtual void operator()(const Tensor query, const Tensor kv_cache,
                          const Tensor indices, const Tensor topk_lens,
                          const double scale, Tensor output) const = 0;

 protected:
  void ValidateCallMetadata(const Tensor query, const Tensor kv_cache,
                            const Tensor indices, const Tensor topk_lens,
                            const double scale, Tensor output) const {
    const std::equal_to<Tensor> same_metadata;
    assert(same_metadata(query_metadata_, query) &&
           same_metadata(kv_cache_metadata_, kv_cache) &&
           same_metadata(indices_metadata_, indices) &&
           same_metadata(topk_lens_metadata_, topk_lens) &&
           same_metadata(output_metadata_, output) && scale == scale_ &&
           "`Fp8SparseMla` call metadata must match descriptor");
  }

  static constexpr size_t kLatentDim = 512;
  static constexpr size_t kRopeDim = 64;
  static constexpr size_t kValueDim = kLatentDim;
  static constexpr size_t kCacheStride = 656;
  static constexpr size_t kGroupSize = 64;
  static constexpr size_t kMaxGroups = 64;
  size_t num_tokens_{0};
  size_t num_heads_{0};
  size_t num_cache_tokens_{0};
  size_t topk_{0};
  size_t groups_{0};
  int device_index_{0};

  const Tensor query_metadata_;
  const Tensor kv_cache_metadata_;
  const Tensor indices_metadata_;
  const Tensor topk_lens_metadata_;
  const double scale_{};
  Tensor output_metadata_;

 private:
  void Validate(const Tensor query, const Tensor kv_cache, const Tensor indices,
                const Tensor topk_lens, const double scale,
                Tensor output) const {
    assert(query.ndim() == 3 && query.dtype() == DataType::kBFloat16 &&
           query.IsContiguous() && query.size(2) == kLatentDim + kRopeDim &&
           "Fp8SparseMla requires bf16 query [tokens, heads, 576]");
    assert(output.ndim() == 3 && output.dtype() == DataType::kBFloat16 &&
           output.IsContiguous() && output.size(0) == query.size(0) &&
           output.size(1) == query.size(1) && output.size(2) == kLatentDim &&
           "Fp8SparseMla requires bf16 output [tokens, heads, 512]");
    assert(kv_cache.ndim() == 3 && kv_cache.dtype() == DataType::kUInt8 &&
           kv_cache.IsContiguous() && kv_cache.size(1) == 1 &&
           kv_cache.size(2) == kCacheStride &&
           "Fp8SparseMla requires uint8 kv_cache [tokens_total, 1, 656]");
    assert(indices.ndim() == 3 && indices.dtype() == DataType::kInt32 &&
           indices.IsContiguous() && indices.size(0) == query.size(0) &&
           indices.size(1) == 1 && topk_lens.numel() == query.size(0) &&
           topk_lens.dtype() == DataType::kInt32 &&
           "Fp8SparseMla requires int32 indices [tokens, 1, topk] and "
           "topk_lens [tokens]");
    assert(indices.size(2) > 0 &&
           ((indices.size(2) + kGroupSize - 1) / kGroupSize) <= kMaxGroups &&
           "Fp8SparseMla requires 1 <= groups <= 64");
    assert((kv_cache.device() == query.device() &&
            indices.device() == query.device() &&
            topk_lens.device() == query.device() &&
            output.device() == query.device()) &&
           "`Fp8SparseMla` requires all tensors on the same device");
  }
};

}  // namespace infini::ops

#endif
