#include <infini/ops/contracts/batch_norm_inference.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::BatchNormInference> {
  static void compute(Frame &f, const Args &a, const Attrs &v) {
    auto &x = f[a.input], &y = f[a.out], &mean = f[a.mean], &variance = f[a.variance];
    const auto spatial = product(a.input, 2);
    for (std::size_t i = 0; i < x.size(); ++i) {
      const auto c = i / spatial % a.input.size(1);
      const auto z = (x[i] - mean[c]) / std::sqrt(variance[c] + v.epsilon);
      y.set(i, z * f.optional(a.scale, c, 1) + f.optional(a.bias, c, 0));
    }
  }
};
} // namespace
struct portable_batch_norm_inference final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::BatchNormInference, Logic>(registry, "batch_norm_inference");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_batch_norm_inference)
