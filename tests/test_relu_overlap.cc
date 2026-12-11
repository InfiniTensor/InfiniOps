#include "common/cuda_style/relu/overlap.h"

#include <iostream>
#include <stdexcept>

using namespace infini::ops;

int main() {
  float storage[64]{};
  const auto view = [&](int offset, Tensor::Strides strides) {
    return Tensor(storage + offset, {2, 2}, DataType::kFloat32,
                  Device(Device::Type::kCpu, 0), std::move(strides));
  };
  // Compare prepared decisions with an independently enumerated address range.
  int cases = 0;
  for (auto strides : {Tensor::Strides{3, 1}, Tensor::Strides{-3, 1},
                       Tensor::Strides{3, -1}, Tensor::Strides{-3, -1}}) {
    const auto input = view(24, strides);
    const auto out = view(36, {3, 1});
    cuda_style::ReluOverlap overlap(input, out);
    for (int offset = 16; offset < 40; ++offset) {
      const auto rebound = view(offset, {3, 1});
      auto low = storage + 63;
      auto high = storage;
      for (int row = 0; row < 2; ++row)
        for (int column = 0; column < 2; ++column) {
          auto address = storage + 24 + row * strides[0] + column * strides[1];
          low = std::min(low, address);
          high = std::max(high, address + 1);
        }
      const bool exact = offset == 24 && strides == rebound.strides();
      const bool expected = !exact && low < storage + offset + 5 && storage + offset < high;
      if (overlap.needs_snapshot(input, rebound) != expected)
        throw std::runtime_error("prepared ReLU overlap differs after rebinding");
      ++cases;
    }
  }
  const auto reversed = view(24, {-3, -1});
  if (cuda_style::ReluOverlap(reversed, reversed).needs_snapshot(reversed, reversed))
    throw std::runtime_error("exact reversed alias should execute in place");
  std::cout << "PASS relu_overlap_cases=" << cases + 1 << '\n';
}
