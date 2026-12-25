#include <infini/ops/contracts/cat.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::Cat> {
  static void compute(Frame &f, const Args &a, const Attrs &v) {
    const auto dim = axis(v.dim, a.out);
    const auto inner = product(a.out, dim + 1);
    auto &out = f[a.out];
    if (!out.size())
      return;
    std::size_t offset = 0;
    for (const auto &child : a.inputs) {
      auto &x = f[child];
      if (!x.size())
        continue;
      const auto block = child.size(dim) * inner;
      for (std::size_t i = 0; i < x.size(); ++i)
        out.set(i / block * a.out.size(dim) * inner + offset + i % block, x[i]);
      offset += block;
    }
  }
};
} // namespace
struct portable_cat final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::Cat, Logic>(registry, "cat");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_cat)
