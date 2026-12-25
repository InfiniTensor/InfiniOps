#include <infini/ops/contracts/rotary_cache.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::RotaryCache> {
  static bool accepts(const Args &a, const Attrs &) { return a.out.size(-1) && a.out.size(-1) % 2 == 0; }
  static void compute(Frame &f, const Args &a, const Attrs &v) {
    auto &y = f[a.out];
    const auto half = a.out.size(-1) / 2;
    for (std::size_t i = 0; i < y.size(); i += 2 * half)
      for (std::size_t j = 0; j < half; ++j) {
        const Real angle = (i / (2 * half)) / std::pow(Real(v.base), Real(j) / half);
        y.set(i + j, std::cos(angle));
        y.set(i + j + half, std::sin(angle));
      }
  }
};
} // namespace
struct portable_rotary_cache final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::RotaryCache, Logic>(registry, "rotary_cache");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_rotary_cache)
