#include <infini/ops/contracts/relu.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::Relu> {
  static void compute(Frame &f, const Args &a, const Attrs &) {
    auto &in = f[a.input], &out = f[a.out];
    for (std::size_t i = 0; i < out.size(); ++i) {
      const auto x = in[i];
      out.set(i, x < 0 ? 0 : x);
    }
  }
};
} // namespace
struct portable_relu final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::Relu, Logic>(registry, "relu");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_relu)
