// Local CPU example. STD normalization, dense BF16, no weight or residual gradient input.
#include <infini/ops/contracts/residual_rms_norm.h>
#include <infini/ops/contracts/residual_rms_norm_backward.h>

#include <cmath>
#include <type_traits>

namespace {
using namespace infini::ops;
using F = contracts::ResidualRmsNorm;
using B = contracts::ResidualRmsNormBackward;
using BF = infini::rt::BFloat16;

template<class T = BF> const T *read(const Tensor &t) {
  return static_cast<const T *>(t.data());
}
template<class T = BF> T *write(const Tensor &t) {
  return const_cast<T *>(read<T>(t));
}

template<class C> Support supports(const Context &ctx, const typename C::Args &a,
                                   const typename C::Attrs &attrs) {
  if (ctx.device.type() != Device::Type::kCpu || ctx.device.index() != 0 ||
      ctx.stream || attrs.mode != 0)
    return Support::No("Expected CPU 0 with null stream and STD mode");
  if constexpr (std::is_same_v<C, B>) {
    if (a.dw || a.dsum) return Support::No("Expected absent dsum and dw");
  }
  bool dense = true;
  C::visit_tensors(a, [&](const char *, const Tensor &t, const char *) {
    dense &= t.IsContiguous();
  });
  return dense ? Support::Yes() : Support::No("Expected dense tensors");
}

template<bool Fused> struct Forward final : sdk::Kernel<F> {
  void execute(const Context &, const F::Args &a, const F::Attrs &attr) override {
    const auto width = a.sum.size(1);
    auto *sum = write(a.sum), *y = write(a.y);
    const auto *x = read(a.x), *skip = read(a.skip), *w = read(a.w);
    auto *r = write<float>(a.r);
    if constexpr (!Fused) {
      for (int64_t i = 0, end = a.sum.numel(); i < end; ++i)
        sum[i] = BF::FromFloat(x[i].ToFloat() + skip[i].ToFloat());
    }
    for (int64_t row = 0; row < a.sum.size(0); ++row) {
      float squares = 0;
      for (int64_t col = 0; col < width; ++col) {
        const auto i = row * width + col;
        if constexpr (Fused) sum[i] = BF::FromFloat(x[i].ToFloat() + skip[i].ToFloat());
        const float s = sum[i].ToFloat();
        squares += s * s;
      }
      r[row] = 1.0f / std::sqrt(squares / width + attr.eps);
      for (int64_t col = 0; col < width; ++col) {
        const auto i = row * width + col;
        const auto u = BF::FromFloat(sum[i].ToFloat() * r[row]);
        y[i] = BF::FromFloat(u.ToFloat() * w[col].ToFloat());
      }
    }
  }
};

template<bool Fused> struct Backward final : sdk::Kernel<B> {
  void execute(const Context &, const B::Args &a, const B::Attrs &) override {
    const auto width = a.sum.size(1);
    auto *dx = write(a.dx), *dskip = write(a.dskip);
    const auto *sum = read(a.sum), *dy = read(a.dy), *w = read(a.w);
    const auto *r = read<float>(a.r);
    if constexpr (!Fused) {
      for (int64_t i = 0, end = a.dy.numel(); i < end; ++i)
        dx[i] = BF::FromFloat(dy[i].ToFloat() * w[i % width].ToFloat());
    }
    for (int64_t row = 0; row < a.sum.size(0); ++row) {
      float dot = 0;
      for (int64_t col = 0; col < width; ++col) {
        const auto i = row * width + col;
        if constexpr (Fused) dx[i] = BF::FromFloat(dy[i].ToFloat() * w[col].ToFloat());
        dot += dx[i].ToFloat() * (sum[i].ToFloat() * r[row]);
      }
      const float mean = dot / width;
      for (int64_t col = 0; col < width; ++col) {
        const auto i = row * width + col;
        const float u = sum[i].ToFloat() * r[row];
        dskip[i] = dx[i] = BF::FromFloat(r[row] * (dx[i].ToFloat() - u * mean));
      }
    }
  }
};

template<class C, class K> sdk::Provider<C> implementation(const char *id) {
  return {id, C::hash, supports<C>,
          [](const Context &, const auto &, const auto &) { return std::make_unique<K>(); },
          Device::Type::kCpu};
}

struct training_selection {
  static void publish(sdk::Registry &registry);
};

void training_selection::publish(sdk::Registry &registry) {
  registry.add<F>(implementation<F, Forward<false>>("example.train.sum"));
  registry.add_variant<F>(implementation<F, Forward<true>>("example.train.fused_sum"));
  registry.add<B>(implementation<B, Backward<false>>("example.train.grad"));
  registry.add_variant<B>(implementation<B, Backward<true>>("example.train.row_grad"));
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, training_selection)
