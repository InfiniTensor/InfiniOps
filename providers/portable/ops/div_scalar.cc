#include <infini/ops/contracts/div_scalar.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::DivScalar> {
  static void compute(Frame &f, const Args &a, const Attrs &v) {
    auto &in = f[a.input], &out = f[a.out];
    for (std::size_t i = 0; i < out.size(); ++i) {
      const auto x = in[i];
      out.set(i, float(x) / float(v.divisor));
    }
  }
};
} // namespace
struct portable_div_scalar final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::DivScalar, Logic>(registry, "div_scalar");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_div_scalar)
