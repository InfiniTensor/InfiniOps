#include <infini/ops/contracts/tril.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::Tril> {
  static void compute(Frame &f, const Args &a, const Attrs &v) {
    auto &x = f[a.input], &out = f[a.out];
    for (std::size_t i = 0; i < x.size(); ++i) {
      const Index col = i % a.input.size(-1), row = i / a.input.size(-1) % a.input.size(-2);
      out.set(i, col - row <= v.diagonal ? x[i] : 0);
    }
  }
};
} // namespace
struct portable_tril final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::Tril, Logic>(registry, "tril");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_tril)
