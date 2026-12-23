#include "../../../../providers/common/cuda_style/embedding/domain.h"

#include <iostream>
#include <stdexcept>

namespace {
using namespace infini::ops;

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}
} // namespace

int main() {
  const Device device(Device::Type::kHygon, 0);
  const auto indices = [&](Tensor::Size count, DataType dtype = DataType::kInt64) {
    return Tensor(nullptr, {count}, dtype, device);
  };
  const auto table = [&](Tensor::Size rows) {
    return Tensor(nullptr, {rows, 4}, DataType::kFloat32, device);
  };
  const auto qualify = [&](const Tensor &input, const Tensor &weight, bool renorm) {
    return cuda_style::embedding_domain(input, weight, renorm, "Hygon Embedding");
  };
  constexpr auto max_indices =
      Tensor::Size{1} + std::numeric_limits<std::uint32_t>::max();
  constexpr auto max_renorm_indices = std::numeric_limits<std::int32_t>::max();
  require(bool(qualify(indices(max_indices, DataType::kInt32), table(4), false)),
          "gather must admit the full unsigned counter domain for signed indices");
  const auto unsigned_indices = indices(2, DataType::kUInt32);
  require(qualify(unsigned_indices, table(4), false).reason ==
              "Hygon Embedding requires signed indices",
          "Hygon must reject unsigned indices before preparing metadata");
  require(cuda_style::embedding_domain(unsigned_indices, table(4), false).reason ==
              "pinned NVIDIA Embedding requires signed indices",
          "sharing the domain must preserve NVIDIA's diagnostic");
  require(!qualify(indices(max_indices + 1), table(4), false),
          "gather must reject an out-of-range element count");
  require(bool(qualify(indices(max_renorm_indices), table(max_indices), true)),
          "renormalization must accept its two boundary counts");
  require(!qualify(indices(Tensor::Size{max_renorm_indices} + 1), table(4), true),
          "renormalization must reject a signed grid overflow");
  require(!qualify(indices(2), table(max_indices + 1), true),
          "renormalization must reject a visited-row overflow");
  require(bool(qualify(indices(0), table(0), false)),
          "empty gather must remain a no-op");
  std::cout << "HYGON_EMBEDDING_DOMAIN_PASSED\n";
}
