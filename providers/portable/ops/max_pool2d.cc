#include <infini/ops/contracts/max_pool2d.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::MaxPool2d> {
  static constexpr bool large_broadcast = true;
  static bool accepts(const Args &a, const Attrs &v) {
    return !a.out.numel() || (v.kernel[0] > 0 && v.kernel[1] > 0 &&
                              std::size_t(v.kernel[0]) <= max_work / a.out.numel() / v.kernel[1]);
  }
  static void compute(Frame &f, const Args &a, const Attrs &v) {
    auto &x = f[a.input], &out = f[a.out];
    const Index h = a.input.size(-2), w = a.input.size(-1);
    const Index oh = a.out.size(-2), ow = a.out.size(-1);
    const auto &stride = v.stride.empty() ? v.kernel : v.stride;
    for (Index i = 0; i < Index(out.size()); ++i) {
      const auto row = (i / ow % oh) * stride[0] - v.padding[0],
                 col = (i % ow) * stride[1] - v.padding[1];
      const auto base = i / (oh * ow) * h * w;
      Real best = -std::numeric_limits<Real>::infinity();
      Index index = -1;
      for (Index r = 0; r < v.kernel[0]; ++r)
        for (Index c = 0; c < v.kernel[1]; ++c) {
          const auto y = row + r * v.dilation[0], z = col + c * v.dilation[1];
          if (y < 0 || z < 0 || y >= h || z >= w)
            continue;
          const auto value = x[base + y * w + z];
          if (index < 0 || value > best || std::isnan(value)) {
            best = value;
            index = y * w + z;
          }
        }
      out.set(i, best);
      if (a.indices)
        f[*a.indices].set(i, index);
    }
  }
};
} // namespace
struct portable_max_pool2d final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::MaxPool2d, Logic>(registry, "max_pool2d");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_max_pool2d)
