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

class Forward final : public sdk::Implementation<Op> {
  const metax::ContextIdentity owner_ = metax::current_context();

public:
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (!metax::primary_stream(ctx) || ctx.device.index() > INT8_MAX ||
        !a.input.IsContiguous() || !a.out.IsContiguous() || a.input.numel() > INT_MAX)
      return Support::No("MetaX ATen GELU requires dense int32 indexing and an explicit primary stream");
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
    const auto n = static_cast<int64_t>(a.input.numel());
    // Borrow this invocation's storage. Dispatch straight to MetaX Torch's
    // native out kernel, without reentering the PrivateUse1 bridge.
    auto x = at::from_blob(const_cast<void *>(a.input.data()), {n}, options);
    auto y = at::from_blob(const_cast<void *>(a.out.data()), {n}, options);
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
