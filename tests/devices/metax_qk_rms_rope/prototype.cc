// Private next registry only. Do not add this experiment to the MACA provider package.
#include <infini/ops/contracts/qk_rms_rope.h>
#include <infini/ops/source_provider.h>
#include "../../../providers/metax/maca/training_backend.h"
#include "../../../providers/metax/maca/common/primary_handle.h"
#include "../../../providers/common/aten/operators/gpu/bfloat16.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::aten_ops::gpu;
using Backend = metax_training::Backend;
using Op = contracts::QkRmsRope;

struct Rows {
  const Bits *x, *w;
  Bits *out;
  float *inv;
  unsigned heads, xt, xh, yt, yh, rt, rh;

  Rows(const Tensor &input, const Tensor &weight, const Tensor &output, const Tensor &stats)
      : x(static_cast<const Bits *>(input.data())), w(static_cast<const Bits *>(weight.data())),
        out(static_cast<Bits *>(const_cast<void *>(output.data()))),
        inv(static_cast<float *>(const_cast<void *>(stats.data()))),
        heads(input.size(1)), xt(input.stride(0)), xh(input.stride(1)),
        yt(output.stride(0)), yh(output.stride(1)), rt(stats.stride(0)), rh(stats.stride(1)) {}
};

__device__ inline float round_bf(float x) { return widen(narrow(x)); }

__device__ inline float affine(float u, float w, bool offset) {
  return round_bf(offset ? u * (1.f + w) : round_bf(u) * w);
}

// A 64-lane C500 wave owns a full 256-column head. Match the FP32 Sum
// tree used by the expression (distances 128, 64, 32, ..., 1).
template<bool Pair>
__global__ void normalize_rotate(Rows q, Rows k, const Bits *cosine, const Bits *sine,
                                 unsigned nq, unsigned rotary, float eps, bool offset) {
  const bool key = blockIdx.x >= nq;
  const auto &a = key ? k : q;
  const unsigned row = blockIdx.x - (key ? nq : 0);
  const unsigned t = row / a.heads, h = row % a.heads;
  const auto *x = a.x + t * a.xt + h * a.xh;
  auto *y = a.out + t * a.yt + h * a.yh;
  const unsigned lane = threadIdx.x;
  float u[4], sq[4];
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    u[j] = widen(x[lane + 64 * j]);
    sq[j] = u[j] * u[j];
  }
  float sum = (sq[0] + sq[2]) + (sq[1] + sq[3]);
#pragma unroll
  for (int delta = 32; delta; delta >>= 1)
    sum += __shfl_down_sync(~0ULL, sum, delta, 64);
  const float total = __shfl_sync(~0ULL, sum, 0, 64);
  const float r = 1.f / sqrtf(total / 256.f + eps);
  if (!lane) a.inv[t * a.rt + h * a.rh] = r;
#pragma unroll
  for (unsigned j = 0; j < 4; ++j)
    u[j] = affine(u[j] * r, widen(a.w[lane + 64 * j]), offset);

#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const unsigned col = lane + 64 * j;
    if (!Pair && col >= rotary) {
      y[col] = narrow(u[j]);
      continue;
    }
    const unsigned half_width = Pair ? 128 : rotary / 2;
    const bool left = col < half_width;
    float other;
    if constexpr (Pair) {
      // Full RoPE partners are already in registers in the same lane.
      other = u[j ^ 2];
    } else {
      const unsigned partner = left ? col + half_width : col - half_width;
      other = affine(widen(x[partner]) * r, widen(a.w[partner]), offset);
    }
    const unsigned pos = t * rotary + col;
    const float p = round_bf(u[j] * widen(cosine[pos]));
    const float s = round_bf((left ? -other : other) * widen(sine[pos]));
    y[col] = narrow(p + s);
  }
}

template<bool Fused>
struct Prototype final : sdk::Implementation<Op> {
  const metax::ContextIdentity owner = metax::current_context();

  Support binding_support(const Context &) const override {
    return owner.context && owner == metax::current_context()
        ? Support::Yes() : Support::No("changed MACA context");
  }

  static Support supports(const Context &ctx, const Op::Args &a, const Op::Attrs &) {
    if (ctx.device.type() != Backend::device || !ctx.stream || !Backend::current(ctx))
      return Support::No("requires a current MACA stream");
    if (a.q.size(2) != 256 || a.q.size(0) > 4096 ||
        a.q.size(1) > 64 || a.k.size(1) > 64 ||
        !a.wq.IsContiguous() || !a.wk.IsContiguous() ||
        !a.cos.IsContiguous() || !a.sin.IsContiguous())
      return Support::No("requires bounded D256 heads and dense weights/tables");
    for (auto x : {&a.q, &a.k, &a.qo, &a.ko, &a.rq, &a.rk}) {
      if (x->ndim() == 3 && x->stride(2) != 1) return Support::No("non-unit column");
      for (int i : {0, 1})
        if (x->stride(i) < 0 || x->stride(i) > 524288) return Support::No("unsupported pitch");
    }
    return Support::Yes();
  }

  void execute(const Context &ctx, const Op::Args &a, const Op::Attrs &v) override {
    const Rows q(a.q, a.wq, a.qo, a.rq), k(a.k, a.wk, a.ko, a.rk);
    const auto *c = static_cast<const Bits *>(a.cos.data());
    const auto *s = static_cast<const Bits *>(a.sin.data());
    const unsigned nq = a.rq.numel(), nk = a.rk.numel(), r = a.cos.size(1);
    const auto stream = static_cast<mcStream_t>(ctx.stream);
    if (Fused && r == 256) {
      normalize_rotate<true><<<nq + nk, 64, 0, stream>>>(q, k, c, s, nq, r, v.eps, v.mode);
      Backend::check_launch();
      return;
    }
    normalize_rotate<false><<<nq, 64, 0, stream>>>(q, q, c, s, nq, r, v.eps, v.mode);
    Backend::check_launch();
    normalize_rotate<false><<<nk, 64, 0, stream>>>(k, k, c, s, nk, r, v.eps, v.mode);
    Backend::check_launch();
  }
};
} // namespace

namespace infini::ops::verification {
void register_qk(sdk::Registry &registry, bool fused) {
  auto p = fused ? sdk::source::make_provider<Prototype<true>>("test.metax.qk.paired")
                 : sdk::source::make_provider<Prototype<false>>("test.metax.qk.split");
  sdk::source::install(registry, std::move(p), Op::key, Op::hash, Device::Type::kMetax, true);
}
} // namespace infini::ops::verification
