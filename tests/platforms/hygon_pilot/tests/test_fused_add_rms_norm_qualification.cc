#include "../../../../providers/common/cuda_style/fused_add_rms_norm/qualification.h"
#include "../../../../providers/hygon/dtk/common/device_qualification.h"

#include <array>
#include <iostream>
#include <stdexcept>

namespace {
using namespace infini::ops;

struct FakeRuntime {
  static constexpr int kSuccess = 0;
  static int GetDevice(int *current) {
    *current = 1;
    return kSuccess;
  }
};

void require(bool result, const char *message) {
  if (!result)
    throw std::runtime_error(message);
}
} // namespace

int main() {
  std::array<float, 64> input{}, residual{}, weights{};
  const Device device(Device::Type::kHygon, 1);
  const auto view = [&](void *data, Tensor::Shape shape, Tensor::Strides stride) {
    return Tensor(data, shape, DataType::kFloat32, device, stride);
  };
  const Tensor a = view(input.data(), {2, 3, 4}, {18, 6, 1});
  const Tensor b = view(residual.data(), {2, 3, 4}, {15, 5, 1});
  const Tensor weight = view(weights.data(), {4}, {1});
  const auto qualify = cuda_style::qualify_fused_add_rms_norm_layout;
  require(bool(qualify(a, b, weight)), "padded uniform rows must be accepted");
  require(bool(qualify(a, b, std::nullopt)), "weight must be optional");
  require(!qualify(view(input.data(), {2, 3, 4}, {19, 6, 1}), b, weight),
          "nonuniform outer input stride must be rejected");
  require(!qualify(a, view(residual.data(), {2, 3, 4}, {40, 8, 2}), weight),
          "strided residual columns must be rejected");
  require(!qualify(a, b, view(weights.data(), {4}, {2})),
          "strided weight must be rejected");
  require(!qualify(view(nullptr, {2, 3, 4}, {18, 6, 1}), b, weight),
          "missing input storage must be rejected");
  require(!qualify(view(input.data(), {4}, {1}), b, weight), "rank 1 must be rejected");
  require(!qualify(view(input.data(), {2, 0}, {1, 1}), b, weight),
          "zero normalized width must be rejected");
  require(!qualify(view(input.data(), {0, 4}, {4, 1}), b, weight),
          "zero launch rows must be rejected");
  require(bool(hygon::qualify_current_device<FakeRuntime>(Context(device), "FusedAddRmsNorm")),
          "the current device must be accepted");
  require(!hygon::qualify_current_device<FakeRuntime>(
              Context(Device(Device::Type::kHygon, 2)), "FusedAddRmsNorm"),
          "a different device must be rejected");
  std::cout << "PASS FusedAddRmsNorm layout and device admission 11 cases\n";
}
