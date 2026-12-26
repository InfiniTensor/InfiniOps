#include "../linked_torch/tensor_view.h"

#include <ATen/ops/native_layer_norm_backward_cuda_dispatch.h>
#include <infini/ops/contracts/layer_norm_backward.h>

#include <array>
#include <climits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Op = contracts::LayerNormBackward;
namespace linked = infini::ops::hygon::linked_torch;

Support qualify(const Context &ctx, const Op::Args &a, const Op::Attrs &) {
  // v1 checks all tensor metadata, masks, contiguity and output disjointness.
  if (a.input.numel() > INT_MAX || a.input.size(-1) > 65535)
    return Support::No("DTK ATen LayerNormBackward requires int32 indexing and width <= 65535");
  int current = -1;
  hipDevice_t owner = -1;
  if (ctx.device.type() != Device::Type::kHygon || !ctx.stream ||
      hipGetDevice(&current) != hipSuccess || current != ctx.device.index() ||
      hipStreamGetDevice(static_cast<hipStream_t>(ctx.stream), &owner) != hipSuccess ||
      owner != current)
    return Support::No("DTK ATen LayerNormBackward requires an explicit stream on the active device");
  return Support::Yes();
}

void store(const std::optional<Tensor> &target, const at::Tensor &result) {
  if (!target) return;
  auto out = linked::view(*target);
  if (!result.defined() || result.scalar_type() != out.scalar_type() || !out.sizes().equals(result.sizes()))
    throw std::runtime_error("Unexpected DTK ATen LayerNorm gradient");
  out.copy_(result);
}

struct Backward final : sdk::Implementation<Op> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.grad_input && !a.grad_weight && !a.grad_bias) return;
    const c10::hip::HIPStreamGuard guard(linked::stream(ctx));
    // The locked HIP entry accepts FP32 saved statistics with reduced
    // precision activations. Keep the original storage dtype for gradients.
    const auto x = linked::view(a.input);
    const auto dy = linked::view(a.grad_out);
    const auto width = x.size(-1);
    // Native backward uses the affine tensors as allocation templates.
    // Unit scale preserves dX when the caller omitted weight. Bias values
    // do not enter the derivative, so reuse the scale's shape and dtype.
    std::optional<at::Tensor> scale;
    if (a.weight) scale = linked::view(*a.weight);
    else if (a.grad_weight || a.grad_bias) scale = at::ones({width}, x.options());
    const auto [dx, dw, db] = at::cuda::native_layer_norm_backward(
        dy, x, {width}, linked::view(a.mean), linked::view(a.rstd), scale,
        a.grad_bias ? scale : std::nullopt,
        {v.need_grad_input, v.need_grad_weight, v.need_grad_bias});
    store(a.grad_input, dx);
    store(a.grad_weight, dw);
    store(a.grad_bias, db);
  }
};

struct hygon_dtk_aten_layer_norm_backward final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_aten_layer_norm_backward::publish(sdk::Registry &registry) {
  registry.add_variant<Op>({
      std::string("hygon.aten.layer_norm_backward:") + Op::hash, Op::hash, qualify,
      [](const Context &, const Op::Args &, const Op::Attrs &) {
        return std::make_unique<Backward>();
      }, Device::Type::kHygon});
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_aten_layer_norm_backward)
