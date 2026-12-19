#pragma once

#include <climits>
#include <stdexcept>

#include "base/build_compressed_slot_mapping.h"
#include "native/cambricon/common.h"

namespace infini::ops {

void CambriconBuildCompressedSlotMappingLaunch(
    cnrtQueue_t queue, int cores, int clusters, Tensor positions, Tensor blocks,
    std::optional<Tensor> offsets, int64_t pages, int64_t page_size,
    int64_t ratio, Tensor slots, Tensor state_table);

template <>
class Operator<BuildCompressedSlotMapping, Device::Type::kCambricon>
    : public BuildCompressedSlotMapping {
 public:
  static bool supports(Tensor positions, Tensor blocks,
                       std::optional<Tensor> offsets, int64_t pages,
                       int64_t page_size, int64_t ratio, Tensor slots,
                       Tensor state_table) {
    const auto device = positions.device();
    if (device.type() != Device::Type::kCambricon || device.index() < 0 ||
        positions.ndim() != 1 || blocks.ndim() != 2 ||
        (ratio != 4 && ratio != 128) || page_size <= 0 ||
        page_size % (ratio == 4 ? 8 : 128) != 0 || pages <= 0 ||
        pages > INT_MAX / page_size) {
      return false;
    }
    const auto usable = [device](const Tensor& t) {
      return t.device() == device && t.IsContiguous() && t.data() && t.numel();
    };
    for (const auto& t : {positions, blocks, slots, state_table})
      if (!usable(t)) return false;
    const auto requests = blocks.size(0);
    return (positions.dtype() == DataType::kInt32 ||
            positions.dtype() == DataType::kInt64) &&
           blocks.dtype() == DataType::kInt32 &&
           slots.dtype() == DataType::kInt32 &&
           state_table.dtype() == DataType::kInt32 &&
           slots.shape() == positions.shape() &&
           state_table.shape() ==
               Tensor::Shape{requests, blocks.size(1) * (page_size / ratio)} &&
           (offsets
                ? offsets->dtype() == DataType::kInt32 && usable(*offsets) &&
                      offsets->shape() == Tensor::Shape{requests + 1}
                : requests == positions.size(0));
  }

  Operator(Tensor positions, Tensor blocks, std::optional<Tensor> offsets,
           int64_t pages, int64_t page_size, int64_t ratio, Tensor slots,
           Tensor state_table)
      : BuildCompressedSlotMapping(positions, blocks, offsets, pages, page_size,
                                   ratio, slots, state_table),
        device_(positions.device()) {
    cnrt_utils::GetLaunchConfig(device_, &cores_, &clusters_);
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor positions, Tensor blocks,
                  std::optional<Tensor> offsets, int64_t pages,
                  int64_t page_size, int64_t ratio, Tensor slots,
                  Tensor state_table) const override {
    if (positions.device() != device_ ||
        !supports(positions, blocks, offsets, pages, page_size, ratio, slots,
                  state_table))
      throw std::invalid_argument("Unsupported Cambricon compressor metadata");
    CambriconBuildCompressedSlotMappingLaunch(
        static_cast<cnrtQueue_t>(stream_), cores_, clusters_, positions, blocks,
        offsets, pages, page_size, ratio, slots, state_table);
    CNRT_CHECK(cnrtGetLastError());
  }

 private:
  Device device_;
  int cores_{};
  int clusters_{};
};

}  // namespace infini::ops
