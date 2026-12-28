#include <infini/ops/contracts/div_tensor.h>
#include <infini/ops/contracts/ordered_rms_norm.h>
#include <infini/ops/contracts/ordered_rms_norm_backward.h>
#include <infini/ops/contracts/sqrt.h>
#include <infini/ops/contracts/sum.h>
#include "../ops/normalization/residual_rms_norm/row_math.h"
#include "../../../common/workspace.h"

#include <algorithm>
#include <limits>
#include <optional>
#include <type_traits>

namespace {
using namespace infini::ops;
using metax::residual::Bits;
using metax::residual::widen;
using metax::residual::narrow;
using metax::residual::check_launch;
using Forward = contracts::OrderedRmsNorm;
using Backward = contracts::OrderedRmsNormBackward;
using Sum = contracts::Sum;
using Root = contracts::Sqrt;
using Div = contracts::DivTensor;
constexpr auto device = Device::Type::kMetax;
constexpr auto fp = DataType::kFloat32;
const Sum::Attrs squares{std::vector<std::int64_t>{1}, false};
const Sum::Attrs projection{std::vector<std::int64_t>{1}, true};
const Sum::Attrs weights{std::vector<std::int64_t>{0}, false};

// Only form pointwise terms here. The selected Sum owns the entire tree,
// including initial zeros, exceptional values and the short-row boundary.
enum class Stage { Square, Projection, Weight };
template<Stage stage>
__global__ void products(const Bits *x, const Bits *w, const Bits *dy,
                         const float *r, float *terms, unsigned count, unsigned width) {
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
    const float v = widen(x[i]);
    if constexpr (stage == Stage::Square) terms[i] = v * v;
    if constexpr (stage == Stage::Projection) terms[i] = (widen(dy[i]) * (1.f + widen(w[i % width]))) * v;
    if constexpr (stage == Stage::Weight) terms[i] = widen(dy[i]) * (v * r[i / width]);
  }
}

__global__ void scale(float *totals, float *ones, unsigned n, float reciprocal, float eps) {
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    totals[i] = totals[i] * reciprocal + eps;
    ones[i] = 1.f;
  }
}

template<bool Back>
__global__ void finish(const Bits *x, const Bits *w, const Bits *dy, const float *r,
                       const float *dr, Bits *out, unsigned count, unsigned width) {
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
    const unsigned row = i / width;
    const float v = widen(x[i]), inv = r[row], gain = 1.f + widen(w[i % width]);
    if constexpr (Back) {
      const float p = widen(dy[i]) * gain;
      const float q = ((dr[row] * -0.5f) * ((inv * inv) * inv)) / float(width);
      out[i] = narrow((p * inv) + (q * (v * 2.f)));
    } else {
      out[i] = narrow((v * inv) * gain);
    }
  }
}

__global__ void store_weights(const float *columns, Bits *dw, unsigned width) {
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < width; i += gridDim.x * blockDim.x)
    dw[i] = narrow(columns[i]);
}

const Bits *read(const Tensor &t) { return static_cast<const Bits *>(t.data()); }
Bits *write(const Tensor &t) { return const_cast<Bits *>(read(t)); }
unsigned blocks(unsigned n) { return (n + 255) / 256; }

// Reuse one FP32 matrix in stream order. All typed regions and the shared
// child scratch tail start on 256-byte boundaries for both allowed widths.
struct Layout {
  Device dev;
  std::size_t rows, width;
  float *terms;
  bool back, dw;
  std::size_t count() const { return rows * width; }
  std::size_t stride() const { return (rows + 63) / 64 * 64; }
  std::size_t bytes() const {
    return (count() + stride() * (back ? 1 : 3) + (dw ? width : 0)) * sizeof(float);
  }
  float *vec(unsigned index) const { return terms ? terms + count() + index * stride() : nullptr; }
  Tensor vector_at(unsigned index) const { return Tensor(vec(index), {rows}, fp, dev); }
  Tensor matrix() const { return Tensor(terms, {rows, width}, fp, dev); }
  Sum::Args row_sum() const {
    if (back) return {matrix(), Tensor(vec(0), {rows, 1}, fp, dev)};
    return {matrix(), vector_at(0)};
  }
  Sum::Args column_sum() const { return {matrix(), Tensor(vec(1), {width}, fp, dev)}; }
  Root::Args root() const { return {vector_at(0), vector_at(1)}; }
  Div::Args inverse(const Tensor &r) const { return {vector_at(2), vector_at(1), r}; }
};

template<class C>
class Ordered final : public sdk::Implementation<C> {
  using Args = typename C::Args;
  using Attrs = typename C::Attrs;
  static constexpr bool back = std::is_same_v<C, Backward>;
  const metax::ContextIdentity owner_ = metax::current_context();
  std::size_t bytes_;
  std::optional<sdk::Plan<Sum>> rows_, cols_;
  std::optional<sdk::Plan<Root>> root_;
  std::optional<sdk::Plan<Div>> inverse_;

  static Layout layout(const Args &a, float *data = nullptr) {
    bool dw = false;
    if constexpr (back) dw = a.dw.has_value();
    return {a.x.device(), a.x.size(0), a.x.size(1), data, back, dw};
  }

public:
  static Support accepts(const Context &ctx, const Args &a, const Attrs &) {
    const auto rows = a.x.size(0), width = a.x.size(1);
    if (!rows || !((width == 2560 && rows <= 1024) || (width == 256 && rows <= 8192)) ||
        !metax::owns_stream(ctx) || !metax::current_context().context)
      return Support::No("MetaX ordered RMSNorm needs bounded rows on the owning stream");
    bool dense = true;
    if constexpr (back) dense = !a.dskip && !a.dsum;
    else dense = !a.skip && !a.sum;
    C::visit_tensors(a, [&](const char *, const Tensor &t, const char *) {
      dense = dense && t.IsContiguous();
    });
    return dense ? Support::Yes() : Support::No("expected dense non-residual ordered RMSNorm");
  }

  static Support children(const sdk::Registry &reg, const Context &ctx, const Args &a, const Attrs &) {
    const auto l = layout(a);
    auto ok = reg.can_prepare<Sum>(ctx, l.row_sum(), back ? projection : squares);
    if (!ok) return ok;
    if constexpr (back) {
      if (a.dw) return reg.can_prepare<Sum>(ctx, l.column_sum(), weights);
    } else {
      ok = reg.can_prepare<Root>(ctx, l.root(), {});
      if (ok) ok = reg.can_prepare<Div>(ctx, l.inverse(a.r), {});
    }
    return ok;
  }

  Ordered(const sdk::Registry &reg, const Context &ctx, const Args &a) {
    const auto l = layout(a);
    rows_.emplace(reg.prepare<Sum>(ctx, l.row_sum(), back ? projection : squares));
    auto tail = rows_->workspace_size_in_bytes();
    if constexpr (back) {
      if (a.dw) {
        cols_.emplace(reg.prepare<Sum>(ctx, l.column_sum(), weights));
        tail = std::max(tail, cols_->workspace_size_in_bytes());
      }
    } else {
      root_.emplace(reg.prepare<Root>(ctx, l.root(), {}));
      inverse_.emplace(reg.prepare<Div>(ctx, l.inverse(a.r), {}));
      tail = std::max({tail, root_->workspace_size_in_bytes(), inverse_->workspace_size_in_bytes()});
    }
    if (tail > std::numeric_limits<std::size_t>::max() - l.bytes())
      throw std::overflow_error("MetaX ordered RMSNorm workspace overflow");
    bytes_ = l.bytes() + tail;
  }

  Support binding_support(const Context &ctx) const override {
    if (!owner_.context || !(metax::current_context() == owner_) || !metax::owns_stream(ctx))
      return Support::No("MetaX ordered RMSNorm requires its preparing context");
    return Support::Yes();
  }
  std::size_t workspace_size_in_bytes() const override { return bytes_; }
  bool capture_safe() const override { return false; }

  void execute(const Context &ctx, const Args &a, const Attrs &attrs) override {
    if constexpr (back)
      provider_detail::check_workspace(ctx, bytes_, 256,
          {&a.dy, &a.x, &a.w, &a.r, &a.dx, a.dw ? &*a.dw : nullptr});
    else
      provider_detail::check_workspace(ctx, bytes_, 256, {&a.x, &a.w, &a.r, &a.y});
    auto l = layout(a, static_cast<float *>(ctx.workspace));
    auto sub = ctx;
    sub.workspace_size_in_bytes = bytes_ - l.bytes();
    sub.workspace = sub.workspace_size_in_bytes ? l.terms + l.bytes() / sizeof(float) : nullptr;
    // Validate every live binding before the first submission, including dw.
    rows_->validate_execution(sub, l.row_sum());
    const auto stream = static_cast<mcStream_t>(ctx.stream);
    const auto *r = static_cast<const float *>(a.r.data());
    const unsigned count = unsigned(l.count()), width = unsigned(l.width);
    if constexpr (back) {
      if (a.dw) cols_->validate_execution(sub, l.column_sum());
      check_launch();
      products<Stage::Projection><<<blocks(count), 256, 0, stream>>>(
          read(a.x), read(a.w), read(a.dy), nullptr, l.terms, count, width);
      check_launch();
      rows_->run(sub, l.row_sum());
      if (a.dw) {
        products<Stage::Weight><<<blocks(count), 256, 0, stream>>>(
            read(a.x), nullptr, read(a.dy), r, l.terms, count, width);
        check_launch();
        cols_->run(sub, l.column_sum());
        store_weights<<<blocks(width), 256, 0, stream>>>(l.vec(1), write(*a.dw), width);
        check_launch();
      }
      finish<true><<<blocks(count), 256, 0, stream>>>(
          read(a.x), read(a.w), read(a.dy), r, l.vec(0), write(a.dx), count, width);
    } else {
      root_->validate_execution(sub, l.root());
      inverse_->validate_execution(sub, l.inverse(a.r));
      check_launch();
      products<Stage::Square><<<blocks(count), 256, 0, stream>>>(
          read(a.x), nullptr, nullptr, nullptr, l.terms, count, width);
      check_launch();
      rows_->run(sub, l.row_sum());
      scale<<<blocks(unsigned(l.rows)), 256, 0, stream>>>(
          l.vec(0), l.vec(2), unsigned(l.rows), 1.f / float(width), attrs.eps);
      check_launch();
      root_->run(sub, l.root());
      inverse_->run(sub, l.inverse(a.r));
      finish<false><<<blocks(count), 256, 0, stream>>>(
          read(a.x), read(a.w), nullptr, r, nullptr, write(a.y), count, width);
    }
    check_launch();
  }
};

template<class C> void add(sdk::Registry &registry) {
  const auto id = std::string("metax.maca.fused_offset.") + C::key;
  registry.add_composed<C>(id, device, Ordered<C>::accepts, Ordered<C>::children,
      [](const sdk::Registry &local, const Context &ctx, const typename C::Args &a,
         const typename C::Attrs &) { return std::make_unique<Ordered<C>>(local, ctx, a); });
  registry.set_default<C>(device, id);
}
struct OrderedTraining {
  static void publish(sdk::Registry &);
};
void OrderedTraining::publish(sdk::Registry &registry) {
  add<Forward>(registry);
  add<Backward>(registry);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, OrderedTraining)
