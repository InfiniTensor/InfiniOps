#include <infini/ops/contracts/convolution.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::Convolution> {
  static bool accepts(const Args &a, const Attrs &) {
    return !a.out.numel() || (a.weight.size(1) && product(a.weight, 1) <= max_work / a.out.numel());
  }
  static void compute(Frame &f, const Args &a, const Attrs &v) {
    auto &x = f[a.input], &w = f[a.weight], &y = f[a.out];
    if (!y.size())
      return;
    const auto rank = a.input.ndim(), cin = a.weight.size(1), cout = a.weight.size(0);
    const auto plane = product(a.input, 2), output = product(a.out, 2), kernel = product(a.weight, 2);
    for (std::size_t i = 0; i < y.size(); ++i) {
      const auto batch = i / output / cout, channel = i / output % cout;
      const auto group = channel / (cout / v.groups);
      float sum = static_cast<float>(f.optional(a.bias, channel, 0));
      for (std::size_t j = 0; j < cin; ++j) {
        for (std::size_t k = 0; k < kernel; ++k) {
          std::size_t p = i % output, r = k, offset = 0, multiplier = 1;
          bool inside = true;
          for (std::size_t d = rank; d-- > 2;) {
            const Index coord = Index(p % a.out.size(d)) * v.stride[d - 2] - v.padding[d - 2] +
                                Index(r % a.weight.size(d)) * v.dilation[d - 2];
            if (coord < 0 || std::size_t(coord) >= a.input.size(d)) {
              inside = false;
              break;
            }
            offset += coord * multiplier;
            multiplier *= a.input.size(d);
            p /= a.out.size(d);
            r /= a.weight.size(d);
          }
          if (inside)
            sum += static_cast<float>(x[((batch * v.groups + group) * cin + j) * plane + offset]) *
                   static_cast<float>(w[(channel * cin + j) * kernel + k]);
        }
      }
      y.set(i, sum);
    }
  }
};
} // namespace
struct portable_convolution final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::Convolution, Logic>(registry, "convolution");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_convolution)
