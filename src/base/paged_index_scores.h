#pragma once
#include <climits>
#include <optional>
#include <stdexcept>

#include "operator.h"
namespace infini::ops {
class PagedIndexScores : public Operator<PagedIndexScores> {
 public:
  PagedIndexScores(const Tensor query, const Tensor weights, const Tensor keys,
                   const Tensor pages, const Tensor requests,
                   const Tensor lengths, std::optional<Tensor> blocks,
                   int64_t page_size, int64_t block_size, Tensor scores) {
    // Packed key rows contain E2M1 nibbles and one UE8M0 scale per 32 channels.
    if (query.ndim() != 3 || !query.size(1) || !query.size(2) ||
        query.size(2) % 32 || query.dtype() != DataType::kBFloat16 ||
        weights.ndim() != 2 || weights.size(0) != query.size(0) ||
        weights.size(1) != query.size(1) || weights.dtype() != query.dtype() ||
        keys.ndim() != 2 || keys.dtype() != DataType::kUInt8 ||
        keys.size(1) != query.size(2) / 32 * 17 || pages.ndim() != 2 ||
        pages.dtype() != DataType::kInt32 || requests.ndim() != 1 ||
        requests.size(0) != query.size(0) ||
        requests.dtype() != DataType::kInt32 ||
        lengths.shape() != requests.shape() ||
        lengths.dtype() != requests.dtype() || scores.ndim() != 2 ||
        scores.dtype() != DataType::kFloat32 ||
        scores.size(0) != query.size(0) || page_size <= 0 ||
        page_size > INT_MAX || block_size <= 0 || block_size > INT_MAX)
      throw std::invalid_argument(
          "PagedIndexScores expects BF16 [T,H,D], [T,H], packed U8 keys, I32 "
          "pages/requests/lengths and F32 [T,N]");
    for (const auto& t :
         {query, weights, keys, pages, requests, lengths, scores}) {
      if (t.device() != query.device() || !t.IsContiguous())
        throw std::invalid_argument("incompatible paged index tensor");
      for (auto n : t.shape())
        if (n > INT_MAX)
          throw std::invalid_argument("paged index dimension overflow");
    }
    if (blocks &&
        (blocks->ndim() != 2 || blocks->size(0) != query.size(0) ||
         blocks->size(1) != (scores.size(1) + block_size - 1) / block_size ||
         blocks->dtype() != DataType::kInt32 ||
         blocks->device() != query.device() || !blocks->IsContiguous()))
      throw std::invalid_argument("invalid paged index block list");
  }
  virtual void operator()(const Tensor query, const Tensor weights,
                          const Tensor keys, const Tensor pages,
                          const Tensor requests, const Tensor lengths,
                          std::optional<Tensor> blocks, int64_t page_size,
                          int64_t block_size, Tensor scores) const = 0;
};
}  // namespace infini::ops
