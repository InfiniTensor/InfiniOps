#include <infini/ops/contracts/qk_rms_rope.h>
#include <infini/ops/contracts/qk_rms_rope_backward.h>
#include <cuda_runtime_api.h>
#include <climits>
#include <type_traits>
#include "device.h"
#include "../../../common/workspace.h"

extern "C" int hipStreamGetDevice(void *, int *);

namespace {
using namespace infini::ops;
using hygon_qkr::Projection;
using Forward = contracts::QkRmsRope;
using Backward = contracts::QkRmsRopeBackward;
constexpr auto device = Device::Type::kHygon;
using Bits = unsigned short;

const Bits *read(const Tensor &t) { return static_cast<const Bits *>(t.data()); }
Bits *write(const Tensor &t) { return const_cast<Bits *>(read(t)); }

// Permit disjoint rows in either order, including gaps between tokens.
// Bound the entire addressed span before narrowing device offsets to int.
bool rows(const Tensor &x) {
  const auto t = x.size(0), h = x.size(1), d = x.size(2);
  if (x.stride(2) != 1 || x.stride(0) < 1 || x.stride(1) < 1 ||
      x.stride(0) > INT_MAX || x.stride(1) > INT_MAX || t > INT_MAX / d / h)
    return false;
  const size_t ts = x.stride(0), hs = x.stride(1);
  if (ts > INT_MAX / t || hs > INT_MAX / h) return false;
  return (hs >= d && ts >= (h - 1) * hs + d) ||
         (ts >= d && hs >= (t - 1) * ts + d);
}

template<class C>
struct Plan final : sdk::Implementation<C> {
  using Args = typename C::Args;
  using Attrs = typename C::Attrs;
  static constexpr bool backward = std::is_same_v<C, Backward>;

  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    const auto d = a.q.size(2), r = a.cos.size(1);
    if (ctx.device.type() != device || (d != 64 && d != 128 && d != 256) ||
        (r != d && r != 64 && r != 32) ||
        !rows(a.q) || !rows(a.k) || !a.cos.IsContiguous() || !a.sin.IsContiguous() ||
        !a.wq.IsContiguous() || !a.wk.IsContiguous() || !a.rq.IsContiguous() || !a.rk.IsContiguous())
      return Support::No("expected 64/128/256 heads, dense tables and full or 32/64-column RoPE");
    if constexpr (backward) {
      if (!rows(a.dqo) || !rows(a.dko) || !a.dq.IsContiguous() ||
          !a.dk.IsContiguous() || (a.dwq && !a.dwq->IsContiguous()) || (a.dwk && !a.dwk->IsContiguous()))
        return Support::No("expected non-overlapping gradient rows and dense output gradients");
    } else if (!a.qo.IsContiguous() || !a.ko.IsContiguous()) {
      return Support::No("expected dense Q/K outputs");
    }
    int current = -1, owner = -1;
    if (cudaGetDevice(&current) != cudaSuccess || current != ctx.device.index() ||
        (ctx.stream && (hipStreamGetDevice(ctx.stream, &owner) || owner != current)))
      return Support::No("Q/K RMS RoPE needs the owning device and stream");
    if (!hygon_qkr::supported_device(current))
      return Support::No("Q/K RMS RoPE requires gfx936 wave64 with 256 threads per block");
    return Support::Yes();
  }

  static Projection bind(const Args &a, const Attrs &v, bool q) {
    const auto &x = q ? a.q : a.k;
    Projection b{{int(x.size(0) * x.size(1)), int(x.size(2)), int(x.stride(1)), v.mode != 0, v.eps,
                  read(x), read(q ? a.wq : a.wk),
                  static_cast<float *>(const_cast<void *>((q ? a.rq : a.rk).data())), nullptr},
                 int(x.stride(0))};
    b.heads = int(x.size(1));
    b.rotary = int(a.cos.size(1));
    b.cosine = read(a.cos);
    b.sine = read(a.sin);
    if constexpr (backward) {
      b.out = write(q ? a.dq : a.dk);
      const auto &dy = q ? a.dqo : a.dko;
      b.dy = read(dy);
      b.dy_pitch = int(dy.stride(1));
      b.dy_token_stride = int(dy.stride(0));
      const auto &dw = q ? a.dwq : a.dwk;
      if (dw) b.dw = write(*dw);
    } else {
      b.out = write(q ? a.qo : a.ko);
    }
    return b;
  }

  explicit Plan(const Args &a) {
    if constexpr (backward) {
      for (bool q : {true, false}) {
        const auto &x = q ? a.q : a.k;
        const auto n = x.size(0) * x.size(1);
        if ((q ? a.dwq : a.dwk) && n > 1024) bytes += ((n + 255) / 256) * x.size(2) * sizeof(float);
      }
    }
  }
  std::size_t workspace_size_in_bytes() const override { return bytes; }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if constexpr (backward) {
      provider_detail::check_workspace(ctx, bytes, alignof(float),
          {&a.dqo, &a.dko, &a.q, &a.k, &a.wq, &a.wk, &a.cos, &a.sin, &a.rq, &a.rk,
           &a.dq, &a.dk, a.dwq ? &*a.dwq : nullptr, a.dwk ? &*a.dwk : nullptr});
    }
    hygon_qkr::launch(bind(a, v, true), bind(a, v, false), static_cast<float *>(ctx.workspace), ctx.stream);
  }

  std::size_t bytes = 0;
};

template<class C>
void add(sdk::Registry &r, const char *name) {
  sdk::Provider<C> provider{name, C::hash, Plan<C>::supports,
      [](const Context &, const typename C::Args &a, const typename C::Attrs &) {
        return std::make_unique<Plan<C>>(a);
      }, device};
#ifdef INFINIOPS_HYGON_QKR_PRIMARY
  r.add_primary<C>(std::move(provider));
#else
  r.add_variant<C>(std::move(provider));
#ifdef INFINIOPS_HYGON_QKR_SELECT
  // Keep the existing default for capture and unsupported layouts. The
  // registry adds the default's live binding checks to selected plans.
  r.install_selector<C>(device,
      [name](const sdk::Registry &registry, const Context &ctx, const typename C::Args &a,
             const typename C::Attrs &v, sdk::Use, std::optional<bool> capture)
          -> std::optional<sdk::Plan<C>> {
        if (capture.value_or(false) || !Plan<C>::supports(ctx, a, v)) return std::nullopt;
        return registry.prepare<C>(ctx, a, v, Policy{name});
      });
#endif
#endif
}

struct hygon_dtk_qk_rms_rope {
  static void publish(sdk::Registry &r);
};

void hygon_dtk_qk_rms_rope::publish(sdk::Registry &r) {
  add<Forward>(r, "hygon.dtk.qk_rms_rope.wave64");
  add<Backward>(r, "hygon.dtk.qk_rms_rope_backward.wave64");
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_qk_rms_rope)
