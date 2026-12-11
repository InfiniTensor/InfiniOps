#include <infini/ops/graph_capture.h>
#include <infini/ops/pooling.h>

#include <array>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
using infini::rt::Device;
using infini::rt::TensorView;
using Dimensions = std::vector<std::int64_t>;
using CaptureHook = std::shared_ptr<infini::ops::GraphCaptureMemory> (*)(const Device &, void *);
using PoolHook = bool (*)(TensorView, const Dimensions &, const Dimensions &, const Dimensions &,
                          const Dimensions &, bool, TensorView, void *);
static_assert(std::is_same_v<decltype(&infini::ops::BeginGraphCaptureMemory), CaptureHook>);
static_assert(std::is_same_v<decltype(&infini::ops::TryMaxPool2dValues), PoolHook>);
} // namespace

int main() {
  std::array<float, 4> input{1, 2, 3, 4};
  float output = -99;
  for (const auto type : {Device::Type::kCpu, Device::Type::kNvidia, Device::Type::kAscend}) {
    const Device device(type, 0);
#ifdef INFINIOPS_TEST_ASCEND_ATEN_HOOKS
    if (type == Device::Type::kAscend) {
      try {
        infini::ops::BeginGraphCaptureMemory(device, nullptr);
      } catch (const std::runtime_error &error) {
        if (std::string(error.what()) == "Ascend graph capture requires an explicit runtime stream")
          continue;
        throw;
      }
      throw std::runtime_error("Ascend capture accepted an unspecified stream");
    }
#endif
    const TensorView source(input.data(), {1, 1, 2, 2}, infini::rt::DataType::kFloat32, device);
    const TensorView target(&output, {1, 1, 1, 1}, infini::rt::DataType::kFloat32, device);
    if (infini::ops::BeginGraphCaptureMemory(device, nullptr) ||
        infini::ops::TryMaxPool2dValues(source, {2, 2}, {2, 2}, {0, 0}, {1, 1},
                                      false, target, nullptr) ||
        output != -99)
      throw std::runtime_error("unexpected capture owner or value-only pooling write");
  }
  std::cout << "FIXED_INFINITENSOR_ATEN_HOOKS_HOST_CHECKS_PASSED\n";
}
