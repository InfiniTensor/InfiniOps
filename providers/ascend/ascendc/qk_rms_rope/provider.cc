#include <infini/ops/contracts/qk_rms_rope.h>
#include <infini/ops/contracts/qk_rms_rope_backward.h>
#include "../../common/stream_binding.h"
#include "../../common/lazy_ascendc.h"
#include "../../../common/workspace.h"
#include "aclrtlaunch_infini_qkr.h"
#include "qkr_pin.h"
#include <algorithm>
#include <climits>
#include <thread>
#include <type_traits>

namespace {
using namespace infini::ops;
using F = contracts::QkRmsRope;
using B = contracts::QkRmsRopeBackward;
using Binding = ascend::cann91::Binding;
using Launch = decltype(&aclrtlaunch_infini_qkr);
static_assert(F::version == 1 && B::version == 1);

Launch launcher(aclrtStream stream) {
  static const auto fn = ascend::cann91::resolve<Launch>(
      "libinfiniops_ascend_qkr.so", INFINIOPS_QKR_SHA256, "aclrtlaunch_infini_qkr", stream);
  return fn;
}

bool projection(const Tensor &x) {
  const auto d = x.size(2), h = x.size(1);
  const auto pitch = static_cast<std::size_t>(x.stride(1));
  return h <= 24 && x.stride(2) == 1 && (pitch == d || pitch == 2 * d) &&
         static_cast<std::size_t>(x.stride(0)) == h * pitch && x.size(0) <= INT_MAX / (h * pitch);
}

template<class Op>
struct Plan final : sdk::Implementation<Op> {
  using Args = typename Op::Args;
  using Attrs = typename Op::Attrs;
  static constexpr bool grad = std::is_same_v<Op, B>;

  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    const auto d = a.q.size(2);
    if ((d != 128 && d != 256) || a.cos.size(1) % 64 || !projection(a.q) || !projection(a.k))
      return Support::No("QKR requires D=128/256, R multiple of 64 and compact or gate-split inputs");
    const auto dense = [](const Tensor &x) { return x.IsContiguous(); };
    if (!dense(a.wq) || !dense(a.wk) || !dense(a.cos) || !dense(a.sin) || !dense(a.rq) || !dense(a.rk))
      return Support::No("QKR requires dense weights, tables and statistics");
    if constexpr (grad) {
      if (!dense(a.dqo) || !dense(a.dko) || !dense(a.dq) || !dense(a.dk) ||
          (a.dwq && !dense(*a.dwq)) || (a.dwk && !dense(*a.dwk)))
        return Support::No("QKR requires dense gradients");
    } else if (!dense(a.qo) || !dense(a.ko)) return Support::No("QKR requires dense outputs");
    aclmdlRICaptureStatus status{};
    aclmdlRI graph = nullptr;
    std::uint32_t ignored = 0;
    if (!Binding::current(ctx).owner ||
        aclrtGetStreamOverflowSwitch(ctx.stream, &ignored) != ACL_SUCCESS ||
        aclmdlRICaptureGetInfo(ctx.stream, &status, &graph) != ACL_SUCCESS ||
        status != ACL_MODEL_RI_CAPTURE_STATUS_NONE)
      return Support::No("QKR requires an active non-capturing 910B2C stream");
    return Support::Yes();
  }

  Plan(const Context &ctx, const Args &a) : binding(Binding::require(ctx)), launch(launcher(binding.stream)) {
    const unsigned q = a.q.size(1), k = a.k.size(1), t = a.q.size(0);
    // Each AIV accumulates only one side's weight gradient.
    const unsigned split = (48 * (q + 4)) / (q + k + 8);
    nq = std::min(split, t);
    nk = std::min(48 - split, t);
    if constexpr (grad)
      if (a.dwq || a.dwk) bytes = (nq + nk) * a.q.size(2) * sizeof(float);
  }

  std::size_t workspace_size_in_bytes() const override { return bytes; }
  Support binding_support(const Context &ctx) const override {
    const auto active = Binding::current(ctx);
    if (failed || owner != std::this_thread::get_id() || active.owner != binding.owner ||
        active.stream != binding.stream || active.stream_id != binding.stream_id)
      return Support::No("QKR requires the original worker, context and stream");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    auto ptr = [](const Tensor &x) { return const_cast<void *>(x.data()); };
    void *gq = nullptr, *gk = nullptr, *dwq = nullptr, *dwk = nullptr, *yq, *yk;
    if constexpr (grad) {
      provider_detail::check_workspace(ctx, bytes, 32,
        {&a.dqo, &a.dko, &a.q, &a.k, &a.wq, &a.wk, &a.cos, &a.sin, &a.rq, &a.rk,
         &a.dq, &a.dk, a.dwq ? &*a.dwq : nullptr, a.dwk ? &*a.dwk : nullptr});
      gq = ptr(a.dqo);
      gk = ptr(a.dko);
      yq = ptr(a.dq);
      yk = ptr(a.dk);
      if (a.dwq) dwq = ptr(*a.dwq);
      if (a.dwk) dwk = ptr(*a.dwk);
    } else {
      yq = ptr(a.qo);
      yk = ptr(a.ko);
    }
    auto submit = [&](unsigned phase) {
      const auto rc = launch(phase == 2 ? 2 : nq + nk, binding.stream,
          ptr(a.q), ptr(a.k), ptr(a.wq), ptr(a.wk), ptr(a.cos), ptr(a.sin), ptr(a.rq), ptr(a.rk),
          gq, gk, yq, yk, dwq, dwk, bytes ? ctx.workspace : nullptr, a.q.size(0), a.q.size(1),
          a.k.size(1), a.q.stride(1), a.k.stride(1), a.q.size(2), a.cos.size(1), v.eps, v.mode, nq, nk, phase);
      if (rc != ACL_SUCCESS) {
        failed = true;
        throw std::runtime_error("QKR submission failed " + std::to_string(rc));
      }
    };
    submit(grad ? 1 : 0);
    if (bytes) submit(2);
  }

  const std::thread::id owner = std::this_thread::get_id();
  const Binding binding;
  const Launch launch;
  unsigned nq, nk;
  std::size_t bytes = 0;
  bool failed = false;
};

template<class Op>
void add(sdk::Registry &r, const char *id) {
  r.add_variant<Op>({id, Op::hash, Plan<Op>::supports,
      [](const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &) {
        return std::make_unique<Plan<Op>>(ctx, a);
      }, Device::Type::kAscend});
}

struct ascend_ascendc_qkr {
  static void publish(sdk::Registry &r);
};
void ascend_ascendc_qkr::publish(sdk::Registry &r) {
  add<F>(r, "ascend.ascendc.qk_rms_rope");
  add<B>(r, "ascend.ascendc.qk_rms_rope_backward");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, ascend_ascendc_qkr)
