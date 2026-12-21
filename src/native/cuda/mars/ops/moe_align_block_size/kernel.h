#ifndef INFINI_OPS_MARS_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_
#define INFINI_OPS_MARS_MOE_ALIGN_BLOCK_SIZE_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/ops/moe_align_block_size/align.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/moe_align_block_size/kernel.h"

namespace infini::ops {

template <>
class Operator<MoeAlignBlockSize, Device::Type::kMars, 0>
    : public CudaMoeAlignBlockSize<Runtime<Device::Type::kMars>> {
 public:
  using CudaMoeAlignBlockSize<
      Runtime<Device::Type::kMars>>::CudaMoeAlignBlockSize;

 protected:
  void Run(const Tensor ids, const std::optional<Tensor> map,
           const int64_t experts, const int64_t tile, Tensor sorted,
           Tensor groups, Tensor total) const override {
    using Backend = Runtime<Device::Type::kMars>;
    if (map || experts != 128 || tile > 256 || numel_ > (1u << 20) ||
        sorted_token_ids_size_ > (1u << 24) || experts_ids_size_ > (1u << 24)) {
      return CudaMoeAlignBlockSize<Backend>::Run(ids, map, experts, tile,
                                                 sorted, groups, total);
    }
    moe_align_block_size_detail::DeviceGuard<Backend> guard{
        static_cast<int>(ids.device().index())};
    mars_moe::Align128<<<1, 256, 0, static_cast<Backend::Stream>(stream_)>>>(
        static_cast<const int*>(ids.data()), static_cast<int*>(sorted.data()),
        static_cast<int*>(groups.data()), static_cast<int*>(total.data()),
        numel_, tile, sorted_token_ids_size_, experts_ids_size_);
  }
};

}  // namespace infini::ops

#endif
