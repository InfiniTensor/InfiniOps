#include <infini/ops/contracts/foreach_mul_scalar.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::ForeachMulScalar> {
  static bool accepts(const Args &a, const Attrs &) {
    return std::all_of(a.self.begin(), a.self.end(), [](auto &t) { return floating(t.dtype()); });
  }
  static void compute(Frame &f, const Args &a, const Attrs &v) {
    for (auto &x : a.self) {
      auto &row = f[x];
      for (std::size_t i = 0; i < row.size(); ++i)
        row.set(i, row[i] * v.alpha);
    }
  }
};
} // namespace
struct portable_foreach_mul_scalar final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::ForeachMulScalar, Logic>(registry, "foreach_mul_scalar");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_foreach_mul_scalar)
