#include <infini/ops/contracts/layer_norm_backward.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::LayerNormBackward> {
  static bool accepts(const Args &a, const Attrs &) { return a.input.size(-1) <= max_elements; }
  static void compute(Frame &f, const Args &a, const Attrs &) {
    auto &x = f[a.input], &dy = f[a.grad_out];
    const auto n = a.input.size(-1);
    std::vector<float> dw(n), db(n);
    for (std::size_t i = 0; i < x.size(); i += n) {
      const float mean = f[a.mean][i / n], inv = f[a.rstd][i / n];
      float sum = 0, weighted = 0;
      for (std::size_t j = 0; j < n; ++j) {
        const float norm = (float(x[i + j]) - mean) * inv, grad = float(dy[i + j]) * float(f.optional(a.weight, j, 1));
        sum += grad;
        weighted += grad * norm;
        dw[j] += float(dy[i + j]) * norm;
        db[j] += float(dy[i + j]);
      }
      if (a.grad_input)
        for (std::size_t j = 0; j < n; ++j) {
          const auto grad = float(dy[i + j]) * float(f.optional(a.weight, j, 1));
          f[*a.grad_input].set(i + j, inv * (grad - (sum + (float(x[i + j]) - mean) * inv * weighted) / n));
        }
    }
    for (std::size_t j = 0; j < n; ++j) {
      if (a.grad_weight)
        f[*a.grad_weight].set(j, dw[j]);
      if (a.grad_bias)
        f[*a.grad_bias].set(j, db[j]);
    }
  }
};
} // namespace
struct portable_layer_norm_backward final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::LayerNormBackward, Logic>(registry, "layer_norm_backward");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_layer_norm_backward)
