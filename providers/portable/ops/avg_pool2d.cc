#include <infini/ops/contracts/avg_pool2d.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::AvgPool2d> {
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
      Real sum = 0;
      Index count = 0;
      for (Index r = row; r < row + v.kernel[0] && r < h + v.padding[0]; ++r)
        for (Index c = col; c < col + v.kernel[1] && c < w + v.padding[1]; ++c) {
          const bool real = r >= 0 && r < h && c >= 0 && c < w;
          if (real)
            sum += x[base + r * w + c];
          if (real || v.count_include_pad)
            ++count;
        }
      out.set(i, sum / v.divisor_override.value_or(count));
    }
  }
};
} // namespace
struct portable_avg_pool2d final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::AvgPool2d, Logic>(registry, "avg_pool2d");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_avg_pool2d)
