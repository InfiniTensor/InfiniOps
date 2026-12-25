#include <infini/ops/contracts/rotary_embedding.h>
#include "portable.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::portable;

struct Logic : Operation<contracts::RotaryEmbedding> {
  static void compute(Frame &f, const Args &a, const Attrs &v) {
    auto &positions = f[a.positions], &cache = f[a.cos_sin_cache];
    if (!positions.size())
      return;
    const auto width = a.cos_sin_cache.size(1), half = width / 2;
    auto rotate = [&](Buffer &x) {
      const auto pitch = x.size() / positions.size();
      for (std::size_t i = 0; i < x.size(); i += v.head_size) {
        const Index pos = positions[i / pitch];
        if (pos < 0 || std::size_t(pos) >= a.cos_sin_cache.size(0))
          throw std::out_of_range("rotary position");
        for (std::size_t j = 0; j < half; ++j) {
          const auto left = i + v.rope_dim_offset + (v.is_neox ? j : 2 * j);
          const auto right = left + (v.is_neox ? half : 1);
          const auto c = cache[pos * width + j],
                     s = cache[pos * width + half + j] * (v.inverse ? -1 : 1);
          const Real p = x[left], q = x[right];
          x.set(left, c * p - s * q);
          x.set(right, s * p + c * q);
        }
      }
    };
    rotate(f[a.query]);
    if (a.key)
      rotate(f[*a.key]);
  }
};
} // namespace
struct portable_rotary_embedding final {
  static void publish(infini::ops::sdk::Registry &registry) {
    infini::ops::portable::install<infini::ops::contracts::RotaryEmbedding, Logic>(registry, "rotary_embedding");
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, portable_rotary_embedding)
