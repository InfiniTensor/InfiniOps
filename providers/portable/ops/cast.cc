#include <infini/ops/contracts/cast.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::Cast> {
  static bool accepts(const Args &a, const Attrs &) {
    return floating(a.input.dtype()) && floating(a.out.dtype());
  }
  static void compute(Frame &f, const Args &a, const Attrs &) {
    auto &in = f[a.input], &out = f[a.out];
    for (std::size_t i = 0; i < out.size(); ++i) {
      const auto x = in[i];
      out.set(i, x);
    }
  }
};
} // namespace
struct portable_cast final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::Cast, Logic>(registry, "cast");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_cast)
