#include <infini/ops/contracts/embedding.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::Embedding> {
  static bool accepts(const Args &a, const Attrs &v) { return !v.max_norm; }
  static void compute(Frame &f, const Args &a, const Attrs &) {
    auto &ids = f[a.input], &w = f[a.weight], &out = f[a.out];
    const auto width = a.weight.size(1);
    for (std::size_t i = 0; i < out.size(); ++i) {
      const Index id = ids[i / width];
      if (id < 0 || std::size_t(id) >= a.weight.size(0))
        throw std::out_of_range("embedding row");
      out.set(i, w[id * width + i % width]);
    }
  }
};
} // namespace
struct portable_embedding final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::Embedding, Logic>(registry, "embedding");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_embedding)
