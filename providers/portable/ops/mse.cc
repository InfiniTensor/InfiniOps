#include <infini/ops/contracts/mse.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::Mse> {
  static void compute(Frame &f, const Args &a, const Attrs &v) {
    auto &x = f[a.input], &target = f[a.target], &out = f[a.out];
    Real sum = 0;
    const auto scale = v.reduction == 1 ? 1.L / x.size() : 1.L;
    for (std::size_t i = 0; i < x.size(); ++i) {
      const auto delta = x[i] - target[i];
      if (a.grad)
        out.set(i, 2 * scale * delta * f[*a.grad][v.reduction ? 0 : i]);
      else if (v.reduction == 0)
        out.set(i, delta * delta);
      else
        sum += delta * delta;
    }
    if (!a.grad && v.reduction)
      out.set(0, sum * scale);
  }
};
} // namespace
struct portable_mse final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::Mse, Logic>(registry, "mse");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_mse)
