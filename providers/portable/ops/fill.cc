#include <infini/ops/contracts/fill.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::Fill> {
  static void compute(Frame &f, const Args &a, const Attrs &v) {
    auto &out = f[a.out];
    for (std::size_t i = 0; i < out.size(); ++i)
      out.set(i, v.value);
  }
};
} // namespace
struct portable_fill final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::Fill, Logic>(registry, "fill");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_fill)
