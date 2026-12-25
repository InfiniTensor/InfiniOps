#include <infini/ops/contracts/gelu.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::Gelu> {
  static void compute(Frame &f, const Args &a, const Attrs &v) {
    auto &in = f[a.input], &out = f[a.out];
    for (std::size_t i = 0; i < out.size(); ++i) {
      const auto x = in[i];
      out.set(i, x * 0.5L *
                     (1 + (v.tanh_approximation
                               ? std::tanh(0.7978845608028654L * (x + 0.044715L * x * x * x))
                               : std::erf(x / std::sqrt(2.L)))));
    }
  }
};
} // namespace
struct portable_gelu final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::Gelu, Logic>(registry, "gelu");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_gelu)
