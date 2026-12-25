#include "kernel.h"
#include <infini/ops/contracts/gelu_backward.h>
#include <infini/ops/contracts/sigmoid_backward.h>
#include <infini/ops/contracts/softplus.h>
#include <infini/ops/contracts/softplus_backward.h>
#include <climits>
#include <memory>
#include <type_traits>

namespace {
using namespace infini::ops;
using cambricon::GateOp;
constexpr auto device = Device::Type::kCambricon;
template<class Op> constexpr bool forward = std::is_same_v<Op, contracts::Softplus>;
template<class Op> constexpr bool sigmoid = std::is_same_v<Op, contracts::SigmoidBackward>;

template<class Op>
Support supports(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &) {
  int active = -1;
  if (ctx.device.type() != device || !ctx.stream || cnrtGetDevice(&active) != cnrtSuccess ||
      active < 0 || static_cast<std::size_t>(active) != ctx.device.index())
    return Support::No("BANG gate requires the owning current device and queue");
  if (a.input.dtype() != DataType::kFloat32 && a.input.dtype() != DataType::kBFloat16)
    return Support::No("BANG training gate supports FP32 and BF16");
  if (!a.input.IsContiguous() || a.input.numel() > INT_MAX / 4)
    return Support::No("BANG gate requires contiguous input with int32 indexing");
  if constexpr (forward<Op>) {
    if (!a.out.IsContiguous()) return Support::No("BANG gate requires contiguous output");
  } else if (!a.grad_output.IsContiguous() || !a.grad_input.IsContiguous())
    return Support::No("BANG gate requires contiguous gradients");
  return Support::Yes();
}

template<class Op>
class Plan final : public sdk::Implementation<Op> {
public:
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &v) override {
    auto op = forward<Op> ? GateOp::Softplus :
        (sigmoid<Op> ? GateOp::SigmoidGrad : GateOp::SoftplusGrad);
    const void *grad = nullptr;
    void *out;
    float beta = 0, threshold = 0;
    if constexpr (forward<Op>) out = const_cast<void *>(a.out.data());
    else {
      grad = a.grad_output.data();
      out = const_cast<void *>(a.grad_input.data());
    }
    if constexpr (std::is_same_v<Op, contracts::GeluBackward>) {
      op = v.tanh_approximation ? GateOp::GeluTanhGrad : GateOp::GeluGrad;
    } else if constexpr (!sigmoid<Op>) {
      beta = static_cast<float>(v.beta);
      threshold = static_cast<float>(v.threshold);
    }
    cambricon::gate(op, a.input.dtype() == DataType::kBFloat16, a.input.data(),
                    grad, out, int(a.input.numel()), beta, threshold, static_cast<cnrtQueue_t>(ctx.stream));
  }
};
template<class Op>
void add(sdk::Registry &r, const char *id) {
  r.add<Op>({id, Op::hash, supports<Op>,
      [](const Context &, const typename Op::Args &, const typename Op::Attrs &) {
        return std::make_unique<Plan<Op>>();
      }, device});
  r.set_default<Op>(device,id);
}
struct cambricon_bang_gate_training final {
  static void publish(sdk::Registry &r);
};

void cambricon_bang_gate_training::publish(sdk::Registry &r) {
  add<contracts::GeluBackward>(r,"cambricon.bang.gelu_backward");
  add<contracts::SigmoidBackward>(r,"cambricon.bang.sigmoid_backward");
  add<contracts::Softplus>(r,"cambricon.bang.softplus");
  add<contracts::SoftplusBackward>(r,"cambricon.bang.softplus_backward");
}
}
INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_gate_training)
