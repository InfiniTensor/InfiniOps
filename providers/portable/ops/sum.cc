#include <infini/ops/contracts/sum.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::Sum> {
  static bool accepts(const Args &a, const Attrs &) { return floating(a.out.dtype()); }
  static void compute(Frame &f, const Args &a, const Attrs &v) {
    auto &x = f[a.input], &y = f[a.out];
    std::vector<bool> reduce(a.input.ndim(), !v.dim || v.dim->empty());
    if (v.dim && a.input.ndim())
      for (auto d : *v.dim)
        reduce.at(axis(d, a.input)) = true;
    std::vector<Real> sums(y.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
      std::size_t k = i, j = 0, scale = 1;
      for (std::size_t d = a.input.ndim(); d-- > 0;) {
        auto extent = a.input.size(d);
        if (!reduce[d]) {
          j += k % extent * scale;
          scale *= extent;
        }
        k /= extent;
      }
      sums.at(j) += x[i];
    }
    for (std::size_t j = 0; j < y.size(); ++j)
      y.set(j, sums[j]);
  }
};
} // namespace
struct portable_sum final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::Sum, Logic>(registry, "sum");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_sum)
