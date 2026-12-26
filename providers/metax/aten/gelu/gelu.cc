#include <infini/ops/contracts/gelu.h>
#include "../../maca/common/context_guard.h"

#include <ATen/ops/from_blob.h>
#include <ATen/ops/gelu_cuda_dispatch.h>
#include <c10/core/InferenceMode.h>
#include <c10/core/StreamGuard.h>
#include <c10/cuda/CUDAStream.h>

#include <climits>

namespace {
using namespace infini::ops;
using Op = contracts::Gelu;

at::ScalarType scalar(DataType type) {
  switch (type) {
    case DataType::kFloat16: return at::kHalf;
    case DataType::kBFloat16: return at::kBFloat16;
    case DataType::kFloat32: return at::kFloat;
    case DataType::kFloat64: return at::kDouble;
    default: throw std::invalid_argument("unsupported MetaX GELU storage");
  }
}

// ATen can address pitched matrices directly. Bound the physical extent
// as well as numel, and keep transposes and overlapping reads out of scope.
bool supported_layout(const Tensor &t) {
  if (t.IsContiguous()) return true;
  if (t.ndim() != 2 || t.stride(1) != 1 || !t.numel() || t.stride(0) < 1)
    return false;
  const auto pitch = static_cast<std::size_t>(t.stride(0));
  return pitch >= t.size(1) && (t.size(0) - 1) <= (INT_MAX - t.size(1)) / pitch;
}

at::Tensor borrow(const Tensor &t, const at::TensorOptions &options, bool flat) {
  auto *data = const_cast<void *>(t.data());
  if (flat) return at::from_blob(data, {int64_t(t.numel())}, options);
  return at::from_blob(data, {int64_t(t.size(0)), int64_t(t.size(1))},
                       {int64_t(t.stride(0)), 1}, options);
}

class Forward final : public sdk::Implementation<Op> {
  const metax::ContextIdentity owner_ = metax::current_context();

public:
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (!metax::primary_stream(ctx) || ctx.device.index() > INT8_MAX ||
        a.input.numel() > INT_MAX || !supported_layout(a.input) || !supported_layout(a.out))
      return Support::No("MetaX ATen GELU requires dense or row-pitched int32 views and an explicit primary stream");
    return Support::Yes();
  }

  Support binding_support(const Context &) const override {
    return owner_.context && metax::current_context() == owner_
               ? Support::Yes() : Support::No("MetaX ATen GELU changed context");
  }

  void execute(const Context &ctx, const Args &a, const Attrs &attrs) override {
    if (!a.input.numel()) return;
    const auto index = static_cast<c10::DeviceIndex>(ctx.device.index());
    const auto external = c10::cuda::getStreamFromExternal(static_cast<mcStream_t>(ctx.stream), index);
    c10::StreamGuard guard(external.unwrap());
    c10::InferenceMode inference;
    const auto options = at::TensorOptions().device(c10::DeviceType::CUDA, index).dtype(scalar(a.input.dtype()));
    const bool flat = a.input.IsContiguous() && a.out.IsContiguous();
    // Borrow this invocation's storage. Dispatch straight to MetaX Torch's
    // native out kernel, without reentering the PrivateUse1 bridge.
    auto x = borrow(a.input, options, flat);
    auto y = borrow(a.out, options, flat);
    at::cuda::gelu_out(y, x, attrs.tanh_approximation ? "tanh" : "none");
    if (y.const_data_ptr() != a.out.data())
      throw std::runtime_error("MetaX GELU unexpectedly replaced the output");
  }
};

struct metax_aten_gelu {
  static void publish(sdk::Registry &registry);
};

void metax_aten_gelu::publish(sdk::Registry &registry) {
  registry.add_variant<Op>({"metax.aten.gelu", Op::hash, Forward::supports,
      [](const Context &, const Op::Args &, const Op::Attrs &) {
        return std::make_unique<Forward>();
      }, Device::Type::kMetax});
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, metax_aten_gelu)
