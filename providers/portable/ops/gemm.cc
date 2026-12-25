#include <infini/ops/contracts/gemm.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::Gemm> {
  static bool accepts(const Args &a, const Attrs &v) {
    return !a.y.numel() || a.a.size(v.trans_a.value_or(0) ? -2 : -1) <= max_work / a.y.numel();
  }
  static void compute(Frame &f, const Args &a, const Attrs &v) {
    const bool ta = v.trans_a.value_or(0), tb = v.trans_b.value_or(0);
    const auto m = a.y.size(-2), n = a.y.size(-1), k = a.a.size(ta ? -2 : -1);
    auto &x = f[a.a], &w = f[a.b], &y = f[a.y];
    for (std::size_t i = 0; i < y.size(); ++i) {
      const auto batch = i / (m * n), row = i / n % m, col = i % n;
      const auto left = x.size() == m * k ? 0 : batch * m * k;
      const auto right = w.size() == k * n ? 0 : batch * k * n;
      Real sum = 0;
      for (std::size_t j = 0; j < k; ++j)
        sum += x[left + (ta ? j * m + row : row * k + j)] * w[right + (tb ? col * k + j : j * n + col)];
      y.set(i, sum * v.alpha.value_or(1));
    }
  }
};
} // namespace
struct portable_gemm final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::Gemm, Logic>(registry, "gemm");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_gemm)
