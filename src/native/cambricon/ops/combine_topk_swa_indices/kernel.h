#pragma once

#include <climits>
#include <stdexcept>

#include "base/combine_topk_swa_indices.h"
#include "native/cambricon/common.h"

namespace infini::ops {

void CambriconCombineTopkSwaIndicesLaunch(
    cnrtQueue_t queue, int cores, int clusters,
    std::optional<Tensor> topk_indices, std::optional<Tensor> query_start_loc,
    Tensor positions, Tensor block_table, int64_t num_pages, int64_t page_size,
    int64_t window_size, int64_t compress_ratio, Tensor combined_indices,
    Tensor combined_lens, Tensor compressed_slot_mapping);

template <>
class Operator<CombineTopkSwaIndices, Device::Type::kCambricon>
    : public CombineTopkSwaIndices {
 public:
  static bool supports(Tensor positions, const std::optional<Tensor>& topk,
                       const std::optional<Tensor>& offsets, Tensor blocks,
                       int64_t pages, int64_t page_size, int64_t window,
                       int64_t ratio, Tensor indices, Tensor lengths,
                       Tensor slots) {
    const auto device = positions.device();
    if (device.type() != Device::Type::kCambricon || device.index() < 0 ||
        positions.ndim() != 1 || blocks.ndim() != 2 || indices.ndim() != 3 ||
        (ratio != 4 && ratio != 128) || page_size <= 0 || page_size % ratio ||
        pages <= 0 || pages > INT_MAX / page_size / 2 || window <= 0 ||
        window > INT_MAX || indices.size(2) > 4096 || blocks.size(1) > 4096)
      return false;
    const auto usable = [device](const Tensor& t) {
      return t.device() == device && t.IsContiguous() && t.data() && t.numel();
    };
    for (const auto& t : {positions, blocks, indices, lengths, slots})
      if (!usable(t)) return false;
    const auto rows = positions.size(0), width = indices.size(2);
    if (topk && (!usable(*topk) || topk->ndim() != 2 || topk->size(0) != rows ||
                 topk->dtype() != DataType::kInt32))
      return false;
    const auto max_raw = blocks.size(1) * static_cast<size_t>(page_size);
    const auto compressed = topk ? topk->size(1) : max_raw / ratio;
    return window <= width && (!topk || window + compressed <= width) &&
           (ratio != 128 || window + compressed <= width) &&
           indices.shape() == Tensor::Shape{rows, 1, width} &&
           indices.dtype() == DataType::kInt32 &&
           blocks.dtype() == DataType::kInt32 &&
           lengths.shape() == Tensor::Shape{rows} &&
           lengths.dtype() == DataType::kInt32 &&
           slots.shape() == lengths.shape() &&
           slots.dtype() == DataType::kInt32 &&
           (positions.dtype() == DataType::kInt32 ||
            positions.dtype() == DataType::kInt64) &&
           (offsets
                ? usable(*offsets) && offsets->dtype() == DataType::kInt32 &&
                      offsets->shape() == Tensor::Shape{blocks.size(0) + 1}
                : rows == blocks.size(0));
  }

  Operator(Tensor positions, std::optional<Tensor> topk,
           std::optional<Tensor> offsets, Tensor blocks, int64_t pages,
           int64_t page_size, int64_t window, int64_t ratio, Tensor indices,
           Tensor lengths, Tensor slots)
      : CombineTopkSwaIndices(positions, topk, offsets, blocks, pages,
                              page_size, window, ratio, indices, lengths,
                              slots),
        device_(positions.device()) {
    cnrt_utils::GetLaunchConfig(device_, &cores_, &clusters_);
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor positions, std::optional<Tensor> topk,
                  std::optional<Tensor> offsets, Tensor blocks, int64_t pages,
                  int64_t page_size, int64_t window, int64_t ratio,
                  Tensor indices, Tensor lengths, Tensor slots) const override {
    if (positions.device() != device_ ||
        !supports(positions, topk, offsets, blocks, pages, page_size, window,
                  ratio, indices, lengths, slots))
      throw std::invalid_argument("Unsupported Cambricon paged sparse indices");
    CambriconCombineTopkSwaIndicesLaunch(
        static_cast<cnrtQueue_t>(stream_), cores_, clusters_, topk, offsets,
        positions, blocks, pages, page_size, window, ratio, indices, lengths,
        slots);
    CNRT_CHECK(cnrtGetLastError());
  }

 private:
  Device device_;
  int cores_{};
  int clusters_{};
};

}  // namespace infini::ops
