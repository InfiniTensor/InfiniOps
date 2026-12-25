#include <common/maca_bfloat16.h>
#include <common/maca_fp16.h>
#include <infini/ops/compat/generated.h>
#include <infini/ops/contracts/causal_conv1d.h>

#include <climits>
#include <functional>
#include <limits>

#include "context.h"

namespace {
using namespace infini::ops;
using Contract = contracts::CausalConv1d;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.causal_conv1d.0";

#include "causal_conv_device.inl"

Support qualify_storage(const Context &context, const Contract::Args &args) {
  const auto support = Contract::validate(context, args, {}, true);
  if (!support)
    return support;
  if (args.weight.size(2) != 4)
    return Support::No("MetaX causal convolution requires K4 and three history elements");
  for (const auto *index : {&args.cu_seqlens, &args.initial_state_indices, &args.final_state_indices})
    if (*index && !(*index)->IsContiguous())
      return Support::No("MetaX causal convolution requires contiguous boundaries and state indices");
  const auto requests = args.cu_seqlens ? args.cu_seqlens->size(0) - 1 : args.input.size(0);
  if (requests >= INT_MAX || args.input.size(2) > 65535 ||
      args.input.size(1) > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max() - 3))
    return Support::No("MetaX causal convolution launch extent exceeds its index bounds");
  return Support::Yes();
}

class NativeConv final : public CausalConv1d {
public:
  NativeConv(const Tensor input, const Tensor weight, Tensor state, const std::optional<Tensor> bias,
             const std::optional<Tensor> cu, const std::optional<Tensor> initial,
             const std::optional<Tensor> final, Tensor out, std::optional<Tensor> final_state)
      : CausalConv1d(input, weight, state, bias, cu, initial, final, out, final_state) {
    layout_.tokens = tokens_;
    layout_.channels = channels_;
    layout_.pool = pool_;
    for (std::size_t i = 0; i < metadata_.size(); ++i)
      if (metadata_[i])
        for (std::size_t d = 0; d < metadata_[i]->ndim(); ++d)
          layout_.strides[i][d] = metadata_[i]->stride(d);
    layout_.cu_i64 = cu && cu->dtype() == DataType::kInt64;
    layout_.initial_i64 = initial && initial->dtype() == DataType::kInt64;
    layout_.final_i64 = final && final->dtype() == DataType::kInt64;
  }

  static bool supports(const Tensor &input, const Tensor &weight, const Tensor &state,
                       const std::optional<Tensor> &bias, const std::optional<Tensor> &cu,
                       const std::optional<Tensor> &initial, const std::optional<Tensor> &final,
                       const Tensor &out, const std::optional<Tensor> &final_state) {
    return bool(qualify_storage(Context(input.device()), {input, weight, state, bias, cu, initial, final, out, final_state}));
  }

  void operator()(const Tensor input, const Tensor weight, Tensor state, const std::optional<Tensor> bias,
                  const std::optional<Tensor> cu, const std::optional<Tensor> initial,
                  const std::optional<Tensor> final, Tensor out, std::optional<Tensor> final_state) const override {
    const Views live{input, weight, state, bias, cu, initial, final, out, final_state};
    for (std::size_t i = 0; i < live.size(); ++i)
      if (live[i].has_value() != metadata_[i].has_value() ||
          (live[i] && (!std::equal_to<Tensor>{}(*live[i], *metadata_[i]) ||
                       (live[i]->numel() && !live[i]->data()))))
        throw std::invalid_argument("MetaX causal convolution metadata changed or nonempty storage is null");

    if (!requests_ || !channels_)
      return;
    Context context(input.device());
    context.stream = stream_;
    const auto stream_support = metax_state::qualify_context(context);
    if (!stream_support)
      throw std::invalid_argument(stream_support.reason);
    switch (dtype_) {
      case DataType::kFloat32: launch<float>(live); break;
      case DataType::kFloat16: launch<__half>(live); break;
      case DataType::kBFloat16: launch<__maca_bfloat16>(live); break;
      default: throw std::logic_error("invalid prepared MetaX causal convolution dtype");
    }
    const auto error = mcPeekAtLastError();
    if (error != mcSuccess)
      throw std::runtime_error(mcGetErrorString(error));
  }

private:
  template<class T>
  void launch(const Views &views) const {
    const auto pointer = [&](std::size_t i) -> void * {
      return views[i] ? const_cast<void *>(views[i]->data()) : nullptr;
    };
    const dim3 grid(static_cast<unsigned>(requests_), static_cast<unsigned>(channels_), 1);
    causal_conv1d_detail::kernel<T><<<grid, 1, 0, static_cast<mcStream_t>(stream_)>>>(
        static_cast<const T *>(pointer(0)), static_cast<const T *>(pointer(1)),
        static_cast<T *>(pointer(2)), static_cast<const T *>(pointer(3)),
        pointer(4), pointer(5), pointer(6), static_cast<T *>(pointer(7)),
        static_cast<T *>(pointer(8)), layout_);
  }

  causal_conv1d_detail::Layout layout_{};
};

struct Mapping : compat::CausalConv1dCanonicalMapping {
  static Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &) {
    const auto valid = qualify_storage(context, args);
    return valid ? metax_state::qualify_context(context) : valid;
  }
};

struct metax_state_causal_conv final {
  static void publish(sdk::Registry &registry);
};

void metax_state_causal_conv::publish(sdk::Registry &registry) {
  compat::add_overload<CausalConv1d, NativeConv, Mapping::Invocation>(registry, "CausalConv1d", provider_id, device, 0);
  compat::add_canonical_native_view<CausalConv1d, NativeConv, Mapping>(registry, provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_state_causal_conv)
