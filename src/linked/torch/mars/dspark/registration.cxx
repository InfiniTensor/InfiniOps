#include <c10/cuda/CUDAFunctions.h>
#include <torch/csrc/utils/pybind.h>

#include <mutex>
#include <unordered_map>

#include "vendor.hpp"
namespace py = pybind11;
namespace infini::ops::mars::dspark::bridge {
static std::mutex mutex;
static std::unordered_map<int, std::weak_ptr<void>> handles;
std::shared_ptr<void> acquire(int index) {
  std::lock_guard<std::mutex> guard(mutex);
  auto h = handles.at(index).lock();
  TORCH_CHECK(h, "Mars handle released");
  return h;
}
// Setup only. Retain the original vendor object for the whole engine lifetime.
struct Registration {
  py::object owner;
  std::shared_ptr<void> handle;
  Registration(py::object obj) : owner(std::move(obj)) {
    int index = c10::cuda::current_device();
    std::lock_guard<std::mutex> guard(mutex);
    TORCH_CHECK(handles[index].expired(), "device already registered");
    handle = std::shared_ptr<void>(
        owner.cast<hctlassExInternalHandleWrapper*>(), [](void*) {});
    handles[index] = handle;
  }
};
PYBIND11_MODULE(_infiniops_dspark, m) {
  py::class_<Registration>(m, "Registration").def(py::init<py::object>());
}
}  // namespace infini::ops::mars::dspark::bridge
