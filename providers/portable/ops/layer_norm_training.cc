#include <infini/ops/contracts/layer_norm_training.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::LayerNormTraining> {
  static void compute(Frame &f, const Args &a, const Attrs &v) {
    auto &x = f[a.input], &y = f[a.out];
    const auto n = a.input.size(-1);
    for (std::size_t i = 0; i < x.size(); i += n) {
      float mean = 0, var = 0;
      for (std::size_t j = 0; j < n; ++j)
        mean += float(x[i + j]) / float(n);
      for (std::size_t j = 0; j < n; ++j)
        var += (float(x[i + j]) - mean) * (float(x[i + j]) - mean) / n;
      const float inv = 1.f / std::sqrt(var + float(v.eps));
      f[a.mean].set(i / n, mean);
      f[a.rstd].set(i / n, inv);
      for (std::size_t j = 0; j < n; ++j)
        y.set(i + j, (float(x[i + j]) - mean) * inv * float(f.optional(a.weight, j, 1)) + float(f.optional(a.bias, j, 0)));
    }
  }
};
} // namespace
struct portable_layer_norm_training final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::LayerNormTraining, Logic>(registry, "layer_norm_training");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_layer_norm_training)
