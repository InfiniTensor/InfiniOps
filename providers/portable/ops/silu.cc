#include <infini/ops/contracts/silu.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::Silu> {
  static void compute(Frame &f, const Args &a, const Attrs &) {
    auto &in = f[a.input], &out = f[a.out];
    for (std::size_t i = 0; i < out.size(); ++i) {
      const auto x = in[i];
      out.set(i, x / (1 + std::exp(-x)));
    }
  }
};
} // namespace
struct portable_silu final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::Silu, Logic>(registry, "silu");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_silu)
