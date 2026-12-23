#include "../../../../providers/common/cuda_style/relu/overlap.h"

#include <infini/ops/contracts/relu.h>

#include <array>
#include <iostream>
#include <stdexcept>

namespace {
using namespace infini::ops;

void require(bool result, const char *message) {
  if (!result)
    throw std::runtime_error(message);
}
} // namespace

int main() {
  const Device device(Device::Type::kHygon, 0);
  const Context context(device);
  std::array<std::int64_t, 20> storage{};
  const auto view = [&](std::size_t start, Tensor::Strides strides = {4, 1}) {
    return Tensor(storage.data() + start, {2, 2}, DataType::kInt64, device, strides);
  };
  const Tensor x = view(0);
  const Tensor y = view(8);
  const cuda_style::ReluOverlap prepared(x, y);
  require(!prepared.needs_snapshot(x, y), "disjoint strided views need no snapshot");
  require(!prepared.needs_snapshot(x, view(6)), "adjacent ranges do not overlap");
  require(!prepared.needs_snapshot(x, x), "exact in-place view needs no snapshot");
  require(prepared.needs_snapshot(x, view(1)), "rebound overlapping output needs a snapshot");
  require(prepared.needs_snapshot(view(1), x), "rebound overlapping input needs a snapshot");
  const Tensor transpose = view(0, {1, 4});
  require(cuda_style::ReluOverlap(x, transpose).needs_snapshot(x, transpose),
          "same storage with a different layout needs a snapshot");
  require(bool(contracts::Relu::validate(context, {x, transpose}, {}, true)),
          "the public contract admits overlapping signed I64 views");
  const Tensor empty(nullptr, {0, 2}, DataType::kInt64, device, {4, 1});
  require(!cuda_style::ReluOverlap(empty, empty).needs_snapshot(empty, empty),
          "an empty invocation needs no scratch");
  std::cout << "HYGON_RELU_LIVE_OVERLAP_PASSED\n";
}
