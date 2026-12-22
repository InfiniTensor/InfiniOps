#pragma once

#include "submission.h"

#include <limits>
#include <stdexcept>
#include <utility>

namespace infini::ops::nvidia_recurrent_delta {

inline bool valid_dimensions(const Geometry &geometry, std::size_t time,
                             std::size_t value_dimension) {
  return time == 1 && value_dimension == geometry.dimension &&
         (geometry.dimension == 64 || geometry.dimension == 128);
}

inline bool bounded_grid(const Geometry &geometry, std::size_t key_heads) {
  const auto maximum = static_cast<std::size_t>(std::numeric_limits<int>::max());
  return geometry.batch < maximum && geometry.value_heads <= 65535 && key_heads <= maximum;
}

inline bool block_capable(int device) {
  // Also queried during rebinding. Fetch only the launch constraint.
  int threads = 0;
  return cudaDeviceGetAttribute(&threads, cudaDevAttrMaxThreadsPerBlock, device) == cudaSuccess &&
         threads >= 256;
}

// Public contract validation precedes these platform-specific restrictions.
inline Support qualify(int device, const Geometry &geometry, const Views &views) {
  if (!valid_dimensions(geometry, views[0]->size(1), views[2]->size(3)) ||
      !bounded_grid(geometry, views[0]->size(2)) ||
      views[0]->stride(3) != 1 || views[1]->stride(3) != 1 ||
      views[2]->stride(3) != 1 || views[8]->stride(3) != 1 ||
      (views[6] && !views[6]->IsContiguous()) ||
      (views[7] && !views[7]->IsContiguous()))
    return Support::No("pinned recurrent delta requires T1, equal D64/128, contiguous inner data/indices and a bounded grid");
  int current = -1;
  if (cudaGetDevice(&current) != cudaSuccess || current != device || !block_capable(current))
    return Support::No("pinned state provider requires the owning NVIDIA device and native block capability");
  return Support::Yes();
}

// Provider-owned metadata; no retained addresses, streams, allocation or Plan.
// The frozen and modern numerical submission policies remain separate.
class Execution {
public:
  static Execution prepare_legacy(Device device, const Geometry &geometry,
                                  std::size_t time, std::size_t value_dimension,
                                  std::size_t key_heads, const Views &views, bool norm) {
    if (device.type() != Device::Type::kNvidia)
      throw std::invalid_argument("recurrent delta requires NVIDIA");
    if (!valid_dimensions(geometry, time, value_dimension))
      throw std::invalid_argument("NVIDIA recurrent delta kernels require T1 and Dk=Dv64/128");
    check_device(device.index());
    if (!block_capable(device.index()))
      throw std::runtime_error("recurrent delta requires 256-thread CUDA blocks");
    if (!bounded_grid(geometry, key_heads))
      throw std::invalid_argument("recurrent delta launch extent unsupported");
    return Execution(geometry, make_layout(views, norm));
  }

  static Execution prepare_modern(int device, const Geometry &geometry,
                                  const Views &views, bool norm) {
    // Retain the modern path's layout-before-device-check order.
    const auto layout = make_layout(views, norm);
    check_device(device);
    return Execution(geometry, layout);
  }

  template <bool Legacy, class Bind>
  void run(int device, cudaStream_t stream, Bind &&bind) const {
    check_device(device);
    const auto buffers = std::forward<Bind>(bind)();
    if constexpr (Legacy)
      submit_legacy(stream, geometry_, layout_, buffers);
    else
      submit(stream, geometry_, layout_, buffers);
  }

private:
  Execution(const Geometry &geometry, const Layout &layout)
      : geometry_(geometry), layout_(layout) {}

  Geometry geometry_;
  Layout layout_;
};

} // namespace infini::ops::nvidia_recurrent_delta
