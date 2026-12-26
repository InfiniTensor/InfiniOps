#include <infini/ops/contracts/layer_norm_training.h>
#include "../../maca/common/context_guard.h"

#include <ATen/ops/from_blob.h>
#include <ATen/ops/native_layer_norm_native.h>
#include <c10/core/StreamGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/core/InferenceMode.h>

#include <climits>

namespace {
using namespace infini::ops;
using Op = contracts::LayerNormTraining;

at::ScalarType scalar(DataType t) {
  if (t == DataType::kBFloat16) return at::kBFloat16;
  if (t == DataType::kFloat16) return at::kHalf;
  return at::kFloat;
}

void *address(const Tensor &t) { return const_cast<void *>(t.data()); }

struct Native final : sdk::Implementation<Op> {
  metax::ContextIdentity owner = metax::current_context();

  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (!metax::primary_stream(ctx) || ctx.device.index() > INT8_MAX ||
        a.input.numel() > INT_MAX)
      return Support::No("MetaX ATen requires an explicit primary stream and int32 indexing");
    return Support::Yes();
  }

  Support binding_support(const Context &) const override {
    if (!owner.context || !(metax::current_context() == owner))
      return Support::No("MetaX ATen requires the preparing primary context");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const auto stream = static_cast<mcStream_t>(ctx.stream);
    const auto index = static_cast<c10::DeviceIndex>(ctx.device.index());
    const auto external = c10::cuda::getStreamFromExternal(stream, index);
    c10::StreamGuard guard(external.unwrap());
    c10::InferenceMode inference;
    const c10::Device device(c10::DeviceType::CUDA, index);
    const auto type = scalar(a.input.dtype());
    const auto options = at::TensorOptions().device(device).dtype(type);
    const auto width = static_cast<int64_t>(a.input.size(-1));
    const auto rows = static_cast<int64_t>(a.input.numel()) / width;
    const auto x = at::from_blob(address(a.input), {rows, width}, options);
    auto vector = [&](const std::optional<Tensor> &t) -> std::optional<at::Tensor> {
      if (!t) return std::nullopt;
      return at::from_blob(address(*t), {width}, options);
    };

    // Native MetaX ATen returns allocated tensors. Keep them on the same
    // allocator stream through the final D2D copy, with no host readback.
    auto [y, mean, rstd] = at::native::layer_norm_cuda(
        x, {width}, vector(a.weight), vector(a.bias), v.eps);
    auto valid = [&](const at::Tensor &t, at::ScalarType dtype, int64_t n) {
      return t.device() == device && t.scalar_type() == dtype &&
             t.is_contiguous() && t.numel() == n;
    };
    if (!valid(y, type, rows * width) || !valid(mean, at::kFloat, rows) ||
        !valid(rstd, at::kFloat, rows))
      throw std::runtime_error("unexpected MetaX ATen LayerNorm output layout or dtype");
    auto copy = [&](const Tensor &dst, const at::Tensor &src) {
      auto rc = mcMemcpyAsync(address(dst), src.const_data_ptr(), src.nbytes(),
                              mcMemcpyDeviceToDevice, stream);
      if (rc != mcSuccess) throw std::runtime_error(mcGetErrorString(rc));
    };
    copy(a.out, y);
    copy(a.mean, mean);
    copy(a.rstd, rstd);
  }
};

struct metax_aten_layer_norm_training {
  static void publish(sdk::Registry &r);
};

void metax_aten_layer_norm_training::publish(sdk::Registry &r) {
  r.add_variant<Op>({"metax.aten.layer_norm_training", Op::hash, Native::supports,
                      [](const Context &, const Op::Args &, const Op::Attrs &) {
                        return std::make_unique<Native>();
                      }, Device::Type::kMetax});
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, metax_aten_layer_norm_training)
