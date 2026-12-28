#include <infini/ops/contracts/ordered_rms_norm.h>
#include <infini/ops/contracts/ordered_rms_norm_backward.h>
#include "../ops/normalization/residual_rms_norm/row_math.h"

#include <type_traits>

namespace {
using namespace infini::ops;
using metax::residual::Bits;
using metax::residual::widen;
using metax::residual::narrow;
using metax::residual::row_sum;
using metax::residual::check_launch;
using Forward = contracts::OrderedRmsNorm;
using Backward = contracts::OrderedRmsNormBackward;
constexpr auto device = Device::Type::kMetax;

template<int Width> constexpr int threads = Width == 256 ? 256 : 512;

// Keep the FP32 products separate and fold the 32-lane sums in order.
// Forward multiplies by the rounded reciprocal, backward divides by Width.
template<int Width, bool Back>
__global__ void normalize(const Bits *x, const Bits *w, const Bits *dy, Bits *out,
                          std::conditional_t<Back, const float, float> *inverse, float eps) {
  constexpr int block = threads<Width>, items = Width / block;
  const int start = blockIdx.x * Width + threadIdx.x;
  float v[items], p[items], acc = 0.f;
#pragma unroll
  for (int i = 0; i < items; ++i) {
    const int offset = start + i * block;
    v[i] = widen(x[offset]);
    const float gain = 1.f + widen(w[threadIdx.x + i * block]);
    if constexpr (Back) {
      p[i] = widen(dy[offset]) * gain;
      acc += p[i] * v[i];
    } else {
      p[i] = gain;
      acc += v[i] * v[i];
    }
  }
  const float sum = row_sum<block>(acc);
  float r, q = 0.f;
  if constexpr (Back) {
    r = inverse[blockIdx.x];
    q = ((sum * -0.5f) * ((r * r) * r)) / float(Width);
  } else {
    r = rsqrtf(sum * (1.f / float(Width)) + eps);
    if (!threadIdx.x) inverse[blockIdx.x] = r;
  }
#pragma unroll
  for (int i = 0; i < items; ++i) {
    const int offset = start + i * block;
    if constexpr (Back) out[offset] = narrow((p[i] * r) + (q * (v[i] * 2.f)));
    else out[offset] = narrow((v[i] * r) * p[i]);
  }
}

template<int Width>
__global__ void weight_gradient(const Bits *x, const Bits *dy, const float *inverse,
                                 Bits *dw, int rows) {
  const int column = blockIdx.x * 32 + threadIdx.x % 32, group = threadIdx.x / 32;
  float acc = 0.f;
  for (int row = group; row < rows; row += 8) {
    const int index = row * Width + column;
    acc += widen(dy[index]) * (widen(x[index]) * inverse[row]);
  }
  __shared__ float partial[256];
  partial[threadIdx.x] = acc;
  __syncthreads();
  if (!group) {
    float total = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) total += partial[i * 32 + threadIdx.x];
    dw[column] = narrow(total);
  }
}

const Bits *read(const Tensor &t) { return static_cast<const Bits *>(t.data()); }
Bits *write(const Tensor &t) { return const_cast<Bits *>(read(t)); }

template<class C>
class Ordered final : public sdk::Implementation<C> {
  using Args = typename C::Args;
  using Attrs = typename C::Attrs;
  static constexpr bool back = std::is_same_v<C, Backward>;
  const metax::ContextIdentity owner_ = metax::current_context();

  template<int Width>
  static void launch(mcStream_t stream, const Args &a, const Attrs &attrs) {
    const int rows = int(a.x.size(0));
    const auto *r = static_cast<const float *>(a.r.data());
    if constexpr (back) {
      normalize<Width, true><<<rows, threads<Width>, 0, stream>>>(
          read(a.x), read(a.w), read(a.dy), write(a.dx), r, 0.f);
      check_launch();
      if (a.dw) {
        weight_gradient<Width><<<Width / 32, 256, 0, stream>>>(
            read(a.x), read(a.dy), r, write(*a.dw), rows);
        check_launch();
      }
    } else {
      normalize<Width, false><<<rows, threads<Width>, 0, stream>>>(
          read(a.x), read(a.w), nullptr, write(a.y), const_cast<float *>(r), attrs.eps);
      check_launch();
    }
  }

public:
  static Support accepts(const Context &ctx, const Args &a, const Attrs &) {
    const auto rows = a.x.size(0), width = a.x.size(1);
    if (!rows || !((width == 2560 && rows <= 1024) || (width == 256 && rows <= 8192)) ||
        !metax::owns_stream(ctx))
      return Support::No("MetaX ordered RMSNorm needs bounded rows on the owning stream");
    bool dense = true;
    if constexpr (back) dense = !a.dskip && !a.dsum;
    else dense = !a.skip && !a.sum;
    C::visit_tensors(a, [&](const char *, const Tensor &t, const char *) {
      dense = dense && t.IsContiguous();
    });
    return dense ? Support::Yes() : Support::No("expected dense non-residual ordered RMSNorm");
  }

  Support binding_support(const Context &ctx) const override {
    if (!owner_.context || !(metax::current_context() == owner_) || !metax::owns_stream(ctx))
      return Support::No("MetaX ordered RMSNorm requires its preparing context");
    return Support::Yes();
  }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Args &a, const Attrs &attrs) override {
    const auto stream = static_cast<mcStream_t>(ctx.stream);
    check_launch();
    if (a.x.size(1) == 256) launch<256>(stream, a, attrs);
    else launch<2560>(stream, a, attrs);
  }
};

template<class C> void add(sdk::Registry &registry) {
  const auto id = std::string("metax.maca.fused_offset.") + C::key;
  registry.add<C>({id, C::hash, Ordered<C>::accepts,
      [](const Context &, const typename C::Args &, const typename C::Attrs &) {
        return std::make_unique<Ordered<C>>();
      }, device});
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
