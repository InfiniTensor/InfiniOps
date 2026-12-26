#include <infini/ops/contracts/gated_activation.h>
#include <infini/ops/contracts/gated_activation_backward.h>
#include "../../common/lazy_ascendc.h"
#include "../../common/stream_binding.h"
#include "aclrtlaunch_infini_gated_activation.h"
#include "gated_activation_pin.h"

#ifdef INFINIOPS_GATE_ACLNN
#include "aclnn_gelu.h"
#endif

#include <algorithm>
#include <cstdint>
#include <limits>
#include <thread>
#include <type_traits>

namespace {
using namespace infini::ops;
using Binding = ascend::cann91::Binding;
using Launch = decltype(&aclrtlaunch_infini_gated_activation);
using Forward = contracts::GatedActivation;
using Backward = contracts::GatedActivationBackward;
static_assert(Forward::version == 1 && Backward::version == 1);
constexpr auto device = Device::Type::kAscend;

template<class Op>
Support supports(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &) {
  // The contract validates shape, spans, alignment and disjointness again
  // at run time. Null data is legal for the bridge's metadata-only probes.
  auto rows = [&](const Tensor &t) {
    return t.device() == ctx.device && t.stride(1) == 1 &&
           t.stride(0) > 0 && std::size_t(t.stride(0)) >= t.size(1) &&
           t.size(0) <= std::numeric_limits<std::int64_t>::max() / std::size_t(t.stride(0));
  };
  bool valid = rows(a.gate) && rows(a.up);
  if constexpr (std::is_same_v<Op, Backward>)
    valid = valid && rows(a.dy) && rows(a.dgate) && rows(a.dup);
  else
    valid = valid && rows(a.y);
  if (!valid) return Support::No("Ascend gated activation requires dense last dimensions and nonoverlapping rows");

  aclmdlRICaptureStatus status{};
  aclmdlRI graph = nullptr;
  std::uint32_t ignored = 0;
  if (!Binding::current(ctx).owner ||
      aclrtGetStreamOverflowSwitch(ctx.stream, &ignored) != ACL_SUCCESS ||
      aclmdlRICaptureGetInfo(ctx.stream, &status, &graph) != ACL_SUCCESS ||
      status != ACL_MODEL_RI_CAPTURE_STATUS_NONE)
    return Support::No("Ascend gated activation requires an active, non-capturing 910B2C stream");
  return Support::Yes();
}

// The pinned sidecar stays loaded for the process lifetime. Resolve its
// entry point once, not on every autograd submission. No context, stream,
// argument or tensor address is shared between plans.
Launch launcher(aclrtStream stream) {
  static const auto entry = ascend::cann91::resolve<Launch>(
      "libinfiniops_ascend_gated_activation.so", INFINIOPS_GATED_ACTIVATION_SHA256,
      "aclrtlaunch_infini_gated_activation", stream);
  return entry;
}

template<class Op>
class BoundPlan : public sdk::Implementation<Op> {
public:
  explicit BoundPlan(const Context &ctx) : binding_(Binding::require(ctx)) {}

  Support binding_support(const Context &ctx) const override {
    const auto active = Binding::current(ctx);
    aclmdlRICaptureStatus status{};
    aclmdlRI graph = nullptr;
    if (failed_ || std::this_thread::get_id() != worker_ || active.owner != binding_.owner ||
        active.stream != binding_.stream || active.stream_id != binding_.stream_id ||
        aclmdlRICaptureGetInfo(active.stream, &status, &graph) != ACL_SUCCESS ||
        status != ACL_MODEL_RI_CAPTURE_STATUS_NONE)
      return Support::No("Ascend gated activation requires its healthy original worker, context and stream");
    return Support::Yes();
  }

protected:
  const std::thread::id worker_ = std::this_thread::get_id();
  const Binding binding_;
  bool failed_ = false;
};

template<class Op>
class Plan final : public BoundPlan<Op> {
public:
  explicit Plan(const Context &ctx) : BoundPlan<Op>(ctx), launch_(launcher(this->binding_.stream)) {}

  void execute(const Context &, const typename Op::Args &a, const typename Op::Attrs &v) override {
    constexpr bool backward = std::is_same_v<Op, Backward>;
    const Tensor *out, *dy = nullptr, *dup = nullptr;
    if constexpr (backward) {
      out = &a.dgate;
      dy = &a.dy;
      dup = &a.dup;
    } else {
      out = &a.y;
    }
    const auto ptr = [](const Tensor *t) { return t ? const_cast<void *>(t->data()) : nullptr; };
    const auto pitch = [](const Tensor *t) -> std::int64_t { return t ? t->stride(0) : 0; };
    // Flatten only when no row boundary hides a gap in any operand.
    const bool flat = a.gate.IsContiguous() && a.up.IsContiguous() && out->IsContiguous() &&
                      (!backward || (dy->IsContiguous() && dup->IsContiguous()));
    const std::int64_t width = flat ? a.gate.numel() : a.gate.size(1);
    const std::int64_t tiles = ((width - 1) / 4096 + 1) * (flat ? 1 : a.gate.size(0));
    // 910B2C has 48 vector cores. Small tensors need only one per tile.
    const auto rc = launch_(std::min<std::int64_t>(tiles, 48), this->binding_.stream,
                            ptr(&a.gate), ptr(&a.up), ptr(dy), ptr(out), ptr(dup),
                            tiles, width, pitch(&a.gate), pitch(&a.up), pitch(dy), pitch(out), pitch(dup),
                            v.act, int64_t(backward));
    if (rc != ACL_SUCCESS) {
      this->failed_ = true;
      throw std::runtime_error("Ascend gated activation launch failed: " + std::to_string(rc));
    }
  }

private:
  Launch launch_;
};

#ifdef INFINIOPS_GATE_ACLNN
class LibraryPlan final : public BoundPlan<Forward> {
  ascend::gate::StagedGelu gelu_;
public:
  LibraryPlan(const Context &ctx, const Forward::Args &a) : BoundPlan(ctx), gelu_(a) {}

  void execute(const Context &, const Forward::Args &a, const Forward::Attrs &) override {
    // Do not retry a partially submitted chain.
    failed_ = true;
    gelu_.run(binding_.stream, a);
    failed_ = false;
  }
};
#endif

template<class Op>
void publish_op(sdk::Registry &registry, const char *name) {
  const auto id = std::string(name) + ":" + Op::hash;
  registry.add<Op>({id, Op::hash, supports<Op>,
      [](const Context &ctx, const typename Op::Args &, const typename Op::Attrs &) {
        return std::make_unique<Plan<Op>>(ctx);
      }, device});
  registry.set_default<Op>(device, id);
}

struct ascend_ascendc_gated_activation final {
  static void publish(sdk::Registry &registry);
};
void ascend_ascendc_gated_activation::publish(sdk::Registry &registry) {
  publish_op<Forward>(registry, "ascend.ascendc.gated_activation");
  publish_op<Backward>(registry, "ascend.ascendc.gated_activation_backward");
#ifdef INFINIOPS_GATE_ACLNN
  registry.add_variant<Forward>({"ascend.aclnn.gated_activation.gelu", Forward::hash,
      [](const Context &ctx, const Forward::Args &a, const Forward::Attrs &v) {
        if (!ascend::gate::StagedGelu::eligible(a, v))
          return Support::No("ACLNN staged GELU requires bounded dense tanh-GELU inputs");
        return supports<Forward>(ctx, a, v);
      },
      [](const Context &ctx, const Forward::Args &a, const Forward::Attrs &) {
        return std::make_unique<LibraryPlan>(ctx, a);
      }, device});
#endif
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, ascend_ascendc_gated_activation)
