#pragma once

#include <infini/rt/peer_access.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <atomic>
#include <vector>

#include "base/musa_fused_allreduce_residual_rms_norm_no_raw.h"
#include "pybind11_utils.h"

namespace infini::ops::peer_rms {
// All Python tensor conversions must finish before entering an eight-way
// rendezvous. Keep argument owners alive until dispatch has returned.
template <class F, class... Args>
void WithoutGil(F fn, const Args&... args) {
  pybind11::gil_scoped_release release;
  fn(args...);
}

class PythonGroup {
 public:
  explicit PythonGroup(std::vector<pybind11::object> signals)
      : signals_(std::move(signals)) {
    if (signals_.size() != 8)
      throw std::invalid_argument("Expected eight signal tensors");
    std::vector<int> devices;
    for (auto& signal : signals_) {
      const auto device = DeviceFromPybind11Handle(signal);
      if (device.type() != Device::Type::kMoore)
        throw std::invalid_argument("Expected Moore signal tensors");
      devices.push_back(device.index());
    }
    if (!infini::rt::EnableAtomicPeerAccess(Device::Type::kMoore, devices))
      throw std::runtime_error("Native atomic peer access unavailable");
    // Reserve a separate range from low-numbered engine group IDs.
    static std::atomic<int64_t> next{int64_t{1} << 60};
    const int64_t group = next.fetch_add(1, std::memory_order_relaxed);
    for (int rank = 0; rank < 8; ++rank)
      ids_.push_back(
          Register(group, rank, TensorFromPybind11Handle(signals_[rank])));
  }
  int64_t comm_id(size_t rank) const { return *ids_.at(rank); }

 private:
  std::vector<pybind11::object> signals_;
  std::vector<std::shared_ptr<const int64_t>> ids_;
};

inline void BindGroup(pybind11::module& m) {
  pybind11::class_<PythonGroup>(m, "PeerRmsGroup")
      .def(pybind11::init<std::vector<pybind11::object>>(),
           pybind11::arg("signals"))
      .def("comm_id", &PythonGroup::comm_id);
}
}  // namespace infini::ops::peer_rms
