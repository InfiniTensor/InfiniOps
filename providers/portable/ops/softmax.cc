#include <infini/ops/contracts/softmax.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::Softmax> {
  static void compute(Frame &f, const Args &a, const Attrs &v) {
    auto &x = f[a.input], &y = f[a.out];
    if (!x.size())
      return;
    // The contract converts before max/subtraction, including mixed storage.
    const auto read = [&](std::size_t i) -> Real {
      const Real value = x[i];
      switch (a.out.dtype()) {
      case DataType::kFloat16: return infini::rt::Float16::FromFloat(float(value)).ToFloat();
      case DataType::kBFloat16: return infini::rt::BFloat16::FromFloat(float(value)).ToFloat();
      case DataType::kFloat32: return float(value);
      case DataType::kFloat64: return double(value);
      default: throw std::logic_error("invalid softmax result dtype");
      }
    };
    const auto d = axis(v.dim, a.input), inner = product(a.input, d + 1);
    const auto n = a.input.ndim() ? a.input.size(d) : 1;
    for (std::size_t row = 0; row < x.size() / n; ++row) {
      const auto start = row / inner * n * inner + row % inner;
      Real maximum = read(start), sum = 0;
      for (std::size_t j = 1; j < n; ++j)
        maximum = std::max(maximum, read(start + j * inner));
      for (std::size_t j = 0; j < n; ++j)
        sum += std::exp(read(start + j * inner) - maximum);
      for (std::size_t j = 0; j < n; ++j)
        y.set(start + j * inner, std::exp(read(start + j * inner) - maximum) / sum);
    }
  }
};
} // namespace
struct portable_softmax final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::Softmax, Logic>(registry, "softmax");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_softmax)
