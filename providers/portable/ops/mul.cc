#include <infini/ops/contracts/mul.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::Mul> {
  static bool accepts(const Args &a, const Attrs &) { return floating(a.out.dtype()); }
  static void compute(Frame &f, const Args &a, const Attrs &) {
    auto at = [&](const Tensor &x, std::size_t i) {
      std::size_t offset = 0, scale = 1;
      for (std::size_t j = 0; j < x.ndim(); ++j) {
        const auto dim = a.out.size(a.out.ndim() - 1 - j), extent = x.size(x.ndim() - 1 - j);
        if (extent != 1)
          offset += i % dim * scale;
        i /= dim;
        scale *= extent;
      }
      return f[x][offset];
    };
    auto &out = f[a.out];
    for (std::size_t i = 0; i < out.size(); ++i)
      out.set(i, at(a.input, i) * at(a.other, i));
  }
};
} // namespace
struct portable_mul final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::Mul, Logic>(registry, "mul");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_mul)
