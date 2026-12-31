#pragma once

#include <infini/ops/detail/device_properties.h>
#include "submission.h"

#include <stdexcept>
#include <utility>

namespace infini::ops::nvidia_chunk_delta {

inline bool valid_dimensions(const Geometry &geometry, std::size_t value_dimension) {
  return value_dimension == geometry.dimension &&
         (geometry.dimension == 64 || geometry.dimension == 128);
}

inline bool bounded_grid(const Geometry &geometry, std::size_t key_heads) {
  const auto maximum = static_cast<std::size_t>(std::numeric_limits<int>::max());
  return geometry.requests < maximum && geometry.value_heads <= 65535 && key_heads <= maximum;
}

inline bool block_capable(int device, std::size_t dimension) {
  device_properties::LaunchLimits<cudaDeviceProp> property{};
  return device_properties::read(property, device, cudaGetDeviceProperties, cudaSuccess) &&
         property.maxThreadsPerBlock >= static_cast<int>(dimension);
}

// Contract validation precedes this platform qualification. Query order and
// reasons retain the existing modern provider's support domain.
inline Support qualify(int device, const Geometry &geometry, const Views &views) {
  if (!valid_dimensions(geometry, views[2]->size(3)) ||
      !bounded_grid(geometry, views[0]->size(2)) ||
      views[0]->stride(3) != 1 || views[1]->stride(3) != 1 ||
      views[2]->stride(3) != 1 || views[9]->stride(3) != 1 ||
      (views[6] && !views[6]->IsContiguous()) ||
      (views[7] && !views[7]->IsContiguous()) ||
      (views[8] && !views[8]->IsContiguous()))
    return Support::No("pinned chunk delta requires equal D64/128, contiguous inner data/indices and a bounded grid");
  std::size_t bytes = 0;
  if (const auto *error = workspace_size(geometry, bytes))
    return Support::No(error);
  int current = -1;
  if (cudaGetDevice(&current) != cudaSuccess || current != device ||
      !block_capable(current, geometry.dimension))
    return Support::No("pinned state provider requires the owning NVIDIA device and native block capability");
  return Support::Yes();
}

// Metadata only: no allocation, retained data address, stream or second Plan.
// Both fronts submit the unchanged kernel through this provider-owned object.
class Execution {
public:
  static Execution prepare_legacy(Device device, const Geometry &geometry,
                                  std::size_t key_heads, const Views &views, bool norm) {
    if (device.type() != Device::Type::kNvidia)
      throw std::invalid_argument("chunk delta requires NVIDIA");
    if (!valid_dimensions(geometry, views[2]->size(3)))
      throw std::invalid_argument("NVIDIA chunk delta kernels require Dk=Dv64/128");
    check_device(device.index());
    if (!block_capable(device.index(), geometry.dimension))
      throw std::runtime_error("chunk delta CUDA block size unsupported");
    if (!bounded_grid(geometry, key_heads))
      throw std::invalid_argument("chunk delta launch extent unsupported");
    const auto bytes = checked_workspace_size(geometry);
    return Execution(geometry, make_layout(views, norm), bytes);
  }

  static Execution prepare_modern(int device, const Geometry &geometry,
                                  const Views &views, bool norm) {
    // Modern preparation previously built layout before checking the context.
    const auto layout = make_layout(views, norm);
    check_device(device);
    return Execution(geometry, layout, checked_workspace_size(geometry));
  }

  std::size_t workspace_size_in_bytes() const { return bytes_; }

  template <bool Legacy, class Bind>
  void run(int device, cudaStream_t stream, void *workspace, std::size_t workspace_bytes,
           Bind &&bind) const {
    check_device(device);
    if constexpr (Legacy) {
      if (!geometry_.requests)
        return;
      if (!workspace || workspace_bytes < bytes_)
        throw std::invalid_argument("chunk delta workspace missing or too small");
    }
    // Inline binding preserves address-access order after all old error checks.
    // Modern Plan retains its existing SDK workspace validation.
    submit(stream, static_cast<float *>(workspace), geometry_, layout_,
           std::forward<Bind>(bind)());
  }

private:
  Execution(const Geometry &geometry, const Layout &layout, std::size_t bytes)
      : geometry_(geometry), layout_(layout), bytes_(bytes) {}

  static std::size_t checked_workspace_size(const Geometry &geometry) {
    std::size_t bytes = 0;
    if (const auto *error = workspace_size(geometry, bytes))
      throw std::overflow_error(error);
    return bytes;
  }

  Geometry geometry_;
  Layout layout_;
  std::size_t bytes_;
};

} // namespace infini::ops::nvidia_chunk_delta
