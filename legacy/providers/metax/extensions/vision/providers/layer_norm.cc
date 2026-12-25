#include <common/maca_bfloat16.h>
#include <common/maca_fp16.h>
#include <mccub/block/block_reduce.cuh>
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>

#include <infini/ops/compat/generated.h>
#include <infini/ops/contracts/layer_norm.h>

#include <algorithm>
#include <cstring>
#include <functional>
#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::LayerNorm;
using Key = LayerNorm;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.layer_norm.0";

#include "layer_norm_device.inl"

Support qualify_launch(const Context &context, const Tensor &input) {
  if (input.ndim() > 8)
    return Support::No("MetaX LayerNorm supports at most eight axes");
  const auto width = input.size(-1);
  const auto max = static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (width > max || input.numel() / width > max)
    return Support::No("MetaX LayerNorm dimensions exceed native indices");
  int ordinal = -1;
  mcCtx_t owner{};
  if (mcGetDevice(&ordinal) != mcSuccess || ordinal != context.device.index() ||
      mcCtxGetCurrent(&owner) != mcSuccess || !owner)
    return Support::No("MetaX LayerNorm requires the current device context");
  if (context.stream) {
    mcCtx_t stream_owner{};
    if (mcStreamGetCtx(static_cast<mcStream_t>(context.stream), &stream_owner) != mcSuccess ||
        stream_owner != owner)
      return Support::No("MetaX LayerNorm requires a stream in the current context");
  }
  return Support::Yes();
}

class NativeLayerNorm final : public Key {
public:
  NativeLayerNorm(const Tensor input, const Tensor weight, const std::optional<Tensor> bias, float eps, Tensor out)
      : Key(input, weight, bias, eps, out) {
    Context context(input.device());
    const auto valid = Contract::validate(context, {input, weight, bias, out}, {eps}, true);
    if (!valid)
      throw std::invalid_argument(valid.reason);
    const auto live = qualify_launch(context, input);
    if (!live)
      throw std::invalid_argument(live.reason);
    int blocks = 0, threads = 0;
    if (mcDeviceGetAttribute(&blocks, mcDeviceAttributeMaxGridDimX, input.device().index()) != mcSuccess ||
        mcDeviceGetAttribute(&threads, mcDeviceAttributeMaxThreadsPerBlock, input.device().index()) != mcSuccess ||
        blocks <= 0 || threads < static_cast<int>(kThreads))
      throw std::invalid_argument("MetaX LayerNorm launch is outside native limits");
    layout_.rank = static_cast<unsigned>(input.ndim());
    layout_.dim = input.size(-1);
    layout_.weight_stride = weight.stride(0);
    layout_.bias_stride = bias ? bias->stride(0) : 0;
    for (std::size_t i = 0; i < input.ndim(); ++i) {
      layout_.shape[i] = input.size(i);
      layout_.input_strides[i] = input.stride(i);
      layout_.out_strides[i] = out.stride(i);
    }
    rows_ = input.numel() / layout_.dim;
    if (rows_ > static_cast<std::size_t>(blocks))
      throw std::invalid_argument("MetaX LayerNorm row grid exceeds native limits");
  }

  static bool supports(const Tensor input, const Tensor weight, const std::optional<Tensor> bias, float eps, Tensor out) {
    const Context context(input.device());
    return Contract::validate(context, {input, weight, bias, out}, {eps}, true) &&
           qualify_launch(context, input);
  }

  void operator()(const Tensor input, const Tensor weight, const std::optional<Tensor> bias, float eps, Tensor out) const override {
    if (!std::equal_to<Tensor>{}(input, input_meta_) || !std::equal_to<Tensor>{}(weight, weight_meta_) ||
        !std::equal_to<Tensor>{}(out, out_meta_) || bias.has_value() != bias_meta_.has_value() ||
        (bias && !std::equal_to<Tensor>{}(*bias, *bias_meta_)) || std::memcmp(&eps, &eps_, sizeof(eps)))
      throw std::invalid_argument("MetaX LayerNorm metadata or epsilon changed after preparation");
    Context context(input.device());
    context.stream = stream_;
    const auto valid = Contract::validate(context, {input, weight, bias, out}, {eps}, true);
    if (!valid)
      throw std::invalid_argument(valid.reason);
    if (!rows_)
      return;
    const auto live = qualify_launch(context, input);
    if (!live)
      throw std::invalid_argument(live.reason);
    switch (input.dtype()) {
      case DataType::kFloat32: launch<float>(input, weight, bias, eps, out); break;
      case DataType::kFloat16: launch<__half>(input, weight, bias, eps, out); break;
      case DataType::kBFloat16: launch<__maca_bfloat16>(input, weight, bias, eps, out); break;
      default: throw std::logic_error("invalid prepared MetaX LayerNorm dtype");
    }
    const auto status = mcPeekAtLastError();
    if (status != mcSuccess)
      throw std::runtime_error(mcGetErrorString(status));
  }

private:
  template <class T>
  void launch(const Tensor &input, const Tensor &weight, const std::optional<Tensor> &bias, float eps, Tensor &out) const {
    LayerNormKernel<T><<<static_cast<unsigned>(rows_), kThreads, 0, static_cast<mcStream_t>(stream_)>>>(
        static_cast<const T *>(input.data()), static_cast<const T *>(weight.data()),
        bias ? static_cast<const T *>(bias->data()) : nullptr, static_cast<T *>(out.data()), layout_, eps);
  }

  Layout layout_{};
  std::size_t rows_{};
};

struct Mapping : compat::LayerNormCanonicalMapping {
  static Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &) {
    return qualify_launch(context, args.input);
  }
};

struct metax_vision_layer_norm final {
  static void publish(sdk::Registry &registry);
};

void metax_vision_layer_norm::publish(sdk::Registry &registry) {
  compat::add_overload<Key, NativeLayerNorm, Mapping::Invocation>(registry, "LayerNorm", provider_id, device, 0);
  compat::add_canonical_native_view<Key, NativeLayerNorm, Mapping>(registry, provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_vision_layer_norm)
