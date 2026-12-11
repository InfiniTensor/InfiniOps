// Device selection and kernel submission from the fixed InfiniOps MoE route.
#include "submission.h"
#include "kernel.cuh"

#include <cassert>

namespace infini::ops::nvidia_moe_alignment {
namespace {

class DeviceGuard {
 public:
  explicit DeviceGuard(int device_index) {
    auto status = cudaGetDevice(&previous_device_);
    assert(status == cudaSuccess &&
           "`MoeAlignBlockSize` failed to query the current CUDA device");

    if (previous_device_ != device_index) {
      status = cudaSetDevice(device_index);
      assert(status == cudaSuccess &&
             "`MoeAlignBlockSize` failed to select the input CUDA device");
      restore_ = true;
    }
  }

  ~DeviceGuard() {
    if (restore_) {
      const auto status = cudaSetDevice(previous_device_);
      assert(status == cudaSuccess &&
             "`MoeAlignBlockSize` failed to restore the CUDA device");
    }
  }

 private:
  int previous_device_{0};

  bool restore_{false};
};

} // namespace

void submit(cudaStream_t stream, const Geometry &geometry,
            const std::int32_t *ids, const std::int32_t *map, std::int32_t map_size,
            std::int32_t *sorted_ids, std::int32_t *experts, std::int32_t *count) {
  DeviceGuard guard{geometry.device_index};
  constexpr int threads = 256;
  const auto shared = static_cast<std::size_t>(geometry.num_experts) * sizeof(std::int32_t);
  moe_align_block_size_detail::MoeAlignBlockSizeKernel<<<1, threads, shared, stream>>>(
      ids, map, sorted_ids, experts, count, geometry.numel, geometry.num_experts,
      geometry.block_size, geometry.sorted_capacity, geometry.expert_capacity, map_size);
  [[maybe_unused]] const auto status = cudaGetLastError();
  assert(status == cudaSuccess && "`MoeAlignBlockSize` CUDA kernel launch failed");
}

} // namespace infini::ops::nvidia_moe_alignment
