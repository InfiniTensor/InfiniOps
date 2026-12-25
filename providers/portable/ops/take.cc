#include <infini/ops/contracts/take.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::Take> {
  static void compute(Frame &f, const Args &a, const Attrs &) {
    auto &x = f[a.input], &ids = f[a.index], &out = f[a.out];
    for (std::size_t i = 0; i < out.size(); ++i) {
      Index j = ids[i];
      if (j < 0)
        j += static_cast<Index>(x.size());
      out.set(i, x[j]);
    }
  }
};
} // namespace
struct portable_take final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::Take, Logic>(registry, "take");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_take)
