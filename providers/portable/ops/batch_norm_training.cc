#include <infini/ops/contracts/batch_norm_training.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::BatchNormTraining> {
  static bool accepts(const Args &a, const Attrs &) {
    return a.input.size(1) && a.input.numel() / a.input.size(1) > 1;
  }
  static void compute(Frame &f, const Args &a, const Attrs &v) {
    auto &x = f[a.input], &y = f[a.out], &rm = f[a.running_mean], &rv = f[a.running_variance];
    const auto channels = a.input.size(1), spatial = product(a.input, 2), n = x.size() / channels;
    std::vector<Real> means(channels), vars(channels);
    for (std::size_t i = 0; i < x.size(); ++i)
      means[i / spatial % channels] += x[i] / n;
    for (std::size_t i = 0; i < x.size(); ++i) {
      const auto c = i / spatial % channels;
      const auto dx = x[i] - means[c];
      vars[c] += dx * dx / n;
    }
    for (std::size_t c = 0; c < channels; ++c) {
      rm.set(c, rm[c] * (1 - v.momentum) + means[c] * v.momentum);
      rv.set(c, rv[c] * (1 - v.momentum) + vars[c] * v.momentum * n / (n - 1));
      f[a.saved_mean].set(c, means[c]);
      f[a.saved_invstd].set(c, 1 / std::sqrt(vars[c] + v.epsilon));
    }
    for (std::size_t i = 0; i < x.size(); ++i) {
      const auto c = i / spatial % channels;
      const auto z = (x[i] - means[c]) / std::sqrt(vars[c] + v.epsilon);
      y.set(i, z * f.optional(a.weight, c, 1) + f.optional(a.bias, c, 0));
    }
  }
};
} // namespace
struct portable_batch_norm_training final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::BatchNormTraining, Logic>(registry, "batch_norm_training");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_batch_norm_training)
