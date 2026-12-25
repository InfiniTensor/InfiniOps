#include <infini/ops/contracts/silu_and_mul.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::SiluAndMul> {
  static void compute(Frame &f, const Args &a, const Attrs &) {
    const auto width = a.out.size(-1);
    auto &in = f[a.input], &out = f[a.out];
    for (std::size_t i = 0; i < out.size(); ++i) {
      const auto j = i + i / width * width;
      out.set(i, in[j] * in[j + width] / (1 + std::exp(-in[j])));
    }
  }
};
} // namespace
struct portable_silu_and_mul final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::SiluAndMul, Logic>(registry, "silu_and_mul");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_silu_and_mul)
