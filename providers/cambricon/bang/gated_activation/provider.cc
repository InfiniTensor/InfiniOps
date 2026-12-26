#include "kernel.h"
#include <infini/ops/contracts/gated_activation.h>
#include <infini/ops/contracts/gated_activation_backward.h>
#include <climits>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kCambricon;
template<class Op> constexpr bool backward = std::is_same_v<Op, contracts::GatedActivationBackward>;

bool rows(const Tensor &t) {
  return t.stride(1) == 1 && t.stride(0) >= 0 &&
         reinterpret_cast<std::uintptr_t>(t.data()) % 2 == 0;
}

template<class Op>
Support supports(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &) {
  int active = -1;
  if (ctx.device.type() != device || !ctx.stream || cnrtGetDevice(&active) != cnrtSuccess ||
      active < 0 || static_cast<std::size_t>(active) != ctx.device.index())
    return Support::No("gated activation needs a queue on the current Cambricon device");
  if (a.gate.numel() > INT_MAX / 2 || !rows(a.gate) || !rows(a.up))
    return Support::No("gated activation needs int32 extents and contiguous row slices");
  if constexpr (backward<Op>) {
    if (!rows(a.dy) || !rows(a.dgate) || !rows(a.dup))
      return Support::No("gated gradients need contiguous row slices");
  } else if (!rows(a.y)) {
    return Support::No("gated output needs contiguous row slices");
  }
  return Support::Yes();
}

template<class Op> class GatePlan final : public sdk::Implementation<Op> {
  cnrtDim3_t grid_{};
  cambricon::GateLayout layout_{};

public:
  GatePlan(const Context &ctx, const typename Op::Args &a) {
    const auto index = ctx.device.index();
    int cores = 0, clusters = 0;
    if (cnrtDeviceGetAttribute(&cores, cnrtAttrMcorePerCluster, index) != cnrtSuccess ||
        cnrtDeviceGetAttribute(&clusters, cnrtAttrClusterCount, index) != cnrtSuccess ||
        cores <= 0 || clusters <= 0)
      throw std::runtime_error("gated activation launch geometry unavailable");
    grid_ = {static_cast<unsigned>(cores), static_cast<unsigned>(clusters), 1};
    layout_.rows = static_cast<int>(a.gate.size(0));
    layout_.width = static_cast<int>(a.gate.size(1));
    layout_.gate = a.gate.stride(0);
    layout_.up = a.up.stride(0);
    bool dense = a.gate.IsContiguous() && a.up.IsContiguous();
    if constexpr (backward<Op>) {
      layout_.dy = a.dy.stride(0);
      layout_.out = a.dgate.stride(0);
      layout_.dup = a.dup.stride(0);
      dense = dense && a.dy.IsContiguous() && a.dgate.IsContiguous() && a.dup.IsContiguous();
    } else {
      layout_.out = a.y.stride(0);
      dense = dense && a.y.IsContiguous();
    }
    if (dense) {
      layout_.width *= layout_.rows;
      layout_.rows = 1;
    }
  }

  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &v) override {
    const void *dy = nullptr, *out, *dup = nullptr;
    if constexpr (backward<Op>) {
      dy = a.dy.data();
      out = a.dgate.data();
      dup = a.dup.data();
    } else {
      out = a.y.data();
    }
    const auto status = cambricon::launch_gated_activation(
        static_cast<cnrtQueue_t>(ctx.stream), grid_, layout_, v.act == 1, a.gate.data(),
        a.up.data(), dy, const_cast<void *>(out), const_cast<void *>(dup));
    if (status != cnrtSuccess) throw std::runtime_error(cnrtGetErrorStr(status));
  }
};

template<class Op> void add(sdk::Registry &r, const char *id) {
  r.add<Op>({id, Op::hash, supports<Op>,
      [](const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &) {
        return std::make_unique<GatePlan<Op>>(ctx, a);
      }, device});
#ifdef INFINIOPS_CAMBRICON_GATED_ACTIVATION_DEFAULT
  r.set_default<Op>(device, id);
#endif
}

struct cambricon_bang_gated_activation final {
  static void publish(sdk::Registry &);
};

void cambricon_bang_gated_activation::publish(sdk::Registry &r) {
  add<contracts::GatedActivation>(r, "cambricon.bang.gated_activation");
  add<contracts::GatedActivationBackward>(r, "cambricon.bang.gated_activation_backward");
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_gated_activation)
