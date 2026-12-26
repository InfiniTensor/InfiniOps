#include "../linked_torch/tensor_view.h"
#include "saturation.h"

#include <ATen/ops/gelu_backward_cuda_dispatch.h>
#include <infini/ops/contracts/gelu_backward.h>

#include <climits>
#include <memory>
#include <string>

namespace {
using namespace infini::ops;
using Op = contracts::GeluBackward;
namespace linked = infini::ops::hygon::linked_torch;

Support qualify(const Context &ctx, const Op::Args &a, const Op::Attrs &) {
  // The v1 rule checks matching floating types, shapes and output disjointness.
  if (!a.input.IsContiguous() || !a.grad_output.IsContiguous() ||
      !a.grad_input.IsContiguous() || a.input.numel() > INT_MAX)
    return Support::No("DTK ATen GELU backward requires contiguous tensors and int32 indexing");
  int current = -1;
  hipDevice_t owner = -1;
  if (ctx.device.type() != Device::Type::kHygon || !ctx.stream ||
      hipGetDevice(&current) != hipSuccess || current != ctx.device.index() ||
      hipStreamGetDevice(static_cast<hipStream_t>(ctx.stream), &owner) != hipSuccess ||
      current != owner)
    return Support::No("DTK ATen GELU backward requires a stream on the active Hygon device");
  return Support::Yes();
}

struct Backward final : sdk::Implementation<Op> {
  void execute(const Context &ctx, const Args &a, const Attrs &attrs) override {
    if (!a.input.numel()) return;
    const c10::hip::HIPStreamGuard guard(linked::stream(ctx));
    const auto grad = linked::view(a.grad_output);
    const auto input = linked::view(a.input);
    auto out = linked::view(a.grad_input);
    at::cuda::gelu_backward_out(out, grad, input, attrs.tanh_approximation ? "tanh" : "none");
    // FP16 values cannot overflow an FP32 square.
    if (attrs.tanh_approximation && a.input.dtype() != DataType::kFloat16)
      hygon::gelu_backward::repair_saturation(ctx.stream, grad.data_ptr(), input.data_ptr(),
          out.data_ptr(), static_cast<unsigned>(a.input.numel()), a.input.dtype() == DataType::kBFloat16);
  }
};

struct hygon_dtk_aten_gelu_backward final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_aten_gelu_backward::publish(sdk::Registry &registry) {
  registry.add_variant<Op>({
      std::string("hygon.aten.gelu_backward:") + Op::hash, Op::hash, qualify,
      [](const Context &, const Op::Args &, const Op::Attrs &) {
        return std::make_unique<Backward>();
      }, Device::Type::kHygon});
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_aten_gelu_backward)
