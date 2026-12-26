#include "../linked_torch/tensor_view.h"

#include <ATen/ops/native_layer_norm_cuda_dispatch.h>
#include <infini/ops/contracts/layer_norm_training.h>

#include <climits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Op = contracts::LayerNormTraining;
namespace linked = infini::ops::hygon::linked_torch;

Support qualify(const Context &ctx, const Op::Args &a, const Op::Attrs &) {
  // The v1 rule checks layout, affine vectors, epsilon and storage overlap.
  if (a.input.numel() > INT_MAX || a.input.size(-1) > 65535)
    return Support::No("DTK ATen LayerNorm requires int32 indexing and width <= 65535");
  int current = -1;
  hipDevice_t owner = -1;
  if (ctx.device.type() != Device::Type::kHygon || !ctx.stream ||
      hipGetDevice(&current) != hipSuccess || current != ctx.device.index() ||
      hipStreamGetDevice(static_cast<hipStream_t>(ctx.stream), &owner) != hipSuccess ||
      owner != current)
    return Support::No("DTK ATen LayerNorm requires a stream on the active Hygon device");
  return Support::Yes();
}

std::optional<at::Tensor> affine(const std::optional<Tensor> &tensor) {
  if (!tensor) return std::nullopt;
  return linked::view(*tensor).to(at::kFloat);
}

struct Forward final : sdk::Implementation<Op> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    // Guard the conversions, native HIP dispatch and all three copies as a
    // unit. Neither addresses nor the stream are retained across runs.
    const c10::hip::HIPStreamGuard guard(linked::stream(ctx));
    const auto x = linked::view(a.input).to(at::kFloat);
    const auto [y, mean, rstd] = at::cuda::native_layer_norm(
        x, {x.size(-1)}, affine(a.weight), affine(a.bias), v.eps);
    if (mean.scalar_type() != at::kFloat || rstd.scalar_type() != at::kFloat ||
        mean.sizes() != rstd.sizes() || mean.size(-1) != 1 ||
        mean.dim() != x.dim() || mean.numel() != x.numel() / x.size(-1))
      throw std::runtime_error("Unexpected DTK ATen LayerNorm statistics");
    linked::view(a.out).copy_(y);
    linked::view(a.mean).copy_(mean);
    linked::view(a.rstd).copy_(rstd);
  }
};

struct hygon_dtk_aten_layer_norm_training final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_aten_layer_norm_training::publish(sdk::Registry &registry) {
  registry.add_variant<Op>({
      std::string("hygon.aten.layer_norm_training:") + Op::hash, Op::hash, qualify,
      [](const Context &, const Op::Args &, const Op::Attrs &) {
        return std::make_unique<Forward>();
      }, Device::Type::kHygon});
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_aten_layer_norm_training)
