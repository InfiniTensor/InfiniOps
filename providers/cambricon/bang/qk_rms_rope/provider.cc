#include "kernel.h"
#include "../../cnnl/common/workspace.h"
#include <infini/ops/contracts/qk_rms_rope.h>
#include <infini/ops/contracts/qk_rms_rope_backward.h>
#include <infini/ops/source_provider.h>

#include <climits>
#include <type_traits>

namespace {
using namespace infini::ops;
using namespace cambricon::qk;
using Forward = contracts::QkRmsRope;
using Backward = contracts::QkRmsRopeBackward;
constexpr auto device = Device::Type::kCambricon;

// Allow Q to be a slice of the interleaved Q/gate projection. The token
// stride must agree with the pitch used by the two-dimensional DMA.
bool packed(const Tensor &x) {
  const auto pitch = x.stride(1);
  return x.stride(2) == 1 && (pitch == width || pitch == 2 * width) &&
         x.stride(0) == static_cast<Tensor::Stride>(x.size(1)) * pitch &&
         x.size(0) <= INT_MAX / (2 * x.size(1) * pitch);
}

// Accept the transpose of a contiguous attention cotangent without
// materializing a second pair of [T,H,D] buffers in global memory.
bool cotangent(const Tensor &x) {
  return x.IsContiguous() ||
         (x.stride(2) == 1 && x.stride(0) == width &&
          x.stride(1) == static_cast<Tensor::Stride>(x.size(0)) * width);
}

const unsigned short *read(const Tensor &x) {
  return static_cast<const unsigned short *>(x.data());
}
unsigned short *write(const Tensor &x) {
  return const_cast<unsigned short *>(read(x));
}

template<class C>
class Paired final : public sdk::Implementation<C> {
  using Args = typename C::Args;
  using Attrs = typename C::Attrs;
  static constexpr bool backward = std::is_same_v<C, Backward>;
  std::size_t workspace_ = 0;

public:
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    // Contract validation already checked ranks, modes, table widths,
    // per-tensor dtypes and disjoint writable views.
    if (ctx.device.type() != device || !ctx.stream || a.q.size(2) != width ||
        a.k.size(1) != 4 ||
        !((a.q.size(1) == 24 && a.cos.size(1) == 64) ||
          (a.q.size(1) == 8 && a.cos.size(1) == width)) ||
        !packed(a.q) || !packed(a.k) || !a.wq.IsContiguous() || !a.wk.IsContiguous() ||
        !a.rq.IsContiguous() || !a.rk.IsContiguous() ||
        !a.cos.IsContiguous() || !a.sin.IsContiguous())
      return Support::No("BANG paired RMS RoPE requires packed D256 GQA and dense tables");
    if constexpr (backward) {
      if (!cotangent(a.dqo) || !cotangent(a.dko) || !a.dq.IsContiguous() ||
          !a.dk.IsContiguous() || (a.dwq && !a.dwq->IsContiguous()) ||
          (a.dwk && !a.dwk->IsContiguous()))
        return Support::No("BANG paired RMS RoPE requires packed cotangents and dense outputs");
    } else if (!a.qo.IsContiguous() || !a.ko.IsContiguous()) {
      return Support::No("BANG paired RMS RoPE requires dense outputs");
    }
    int active = -1;
    unsigned long long id;
    if (cnrtGetDevice(&active) != cnrtSuccess || active < 0 ||
        active != ctx.device.index() ||
        cnrtQueueGetId(static_cast<cnrtQueue_t>(ctx.stream), &id) != cnrtSuccess)
      return Support::No("BANG paired RMS RoPE requires an active MLU and explicit queue");
    return Support::Yes();
  }

  Paired(const Context &, const Args &a, const Attrs &) {
    if constexpr (backward)
      workspace_ = (int(bool(a.dwq)) + int(bool(a.dwk))) * workers * width * sizeof(float);
  }
  std::size_t workspace_size_in_bytes() const override { return workspace_; }
  bool capture_safe() const override { return false; }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    auto side = [](const Tensor &x, const Tensor &w, const Tensor &r) {
      return Side{read(x), read(w), static_cast<float *>(const_cast<void *>(r.data())),
                  nullptr, int(x.stride(1)), nullptr, nullptr, nullptr};
    };
    Pair pair{side(a.q, a.wq, a.rq), side(a.k, a.wk, a.rk), read(a.cos), read(a.sin),
              int(a.q.size(0)), v.eps, bool(v.mode)};
    if constexpr (backward) {
      cambricon::cnnl::check_workspace(ctx, workspace_,
          {&a.q, &a.k, &a.wq, &a.wk, &a.cos, &a.sin, &a.rq, &a.rk, &a.dqo, &a.dko,
           &a.dq, &a.dk, a.dwq ? &*a.dwq : nullptr, a.dwk ? &*a.dwk : nullptr});
      auto *scratch = static_cast<float *>(ctx.workspace);
      auto bind = [&](Side &s, const Tensor &dy, const Tensor &dx, const std::optional<Tensor> &dw) {
        s.dy = read(dy);
        if (!dy.IsContiguous()) s.dy_head_stride = int(dy.stride(1));
        s.out = write(dx);
        if (dw) {
          s.dw = write(*dw);
          s.partials = scratch;
          scratch += workers * width;
        }
      };
      bind(pair.q, a.dqo, a.dq, a.dwq);
      bind(pair.k, a.dko, a.dk, a.dwk);
    } else {
      pair.q.out = write(a.qo);
      pair.k.out = write(a.ko);
    }
    launch(static_cast<cnrtQueue_t>(ctx.stream), pair, int(a.q.size(1)), int(a.cos.size(1)));
  }
};

template<class C> void add(sdk::Registry &r) {
  auto p = sdk::source::make_provider<Paired<C>>(std::string("cambricon.bang.paired.") + C::key);
  p.device = device;
  r.add<C>(std::move(p));
}

struct cambricon_bang_qk_rms_rope {
  static void publish(sdk::Registry &);
};

void cambricon_bang_qk_rms_rope::publish(sdk::Registry &r) {
  add<Forward>(r);
  add<Backward>(r);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_qk_rms_rope)
