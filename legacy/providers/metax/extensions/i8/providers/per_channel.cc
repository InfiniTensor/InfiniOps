#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>
#include <common/maca_bfloat16.h>
#include <common/maca_fp16.h>

#include <infini/ops/compat/generated.h>
#include <infini/ops/contracts/per_channel_quant_i8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
using namespace infini::ops;
using Contract = contracts::PerChannelQuantI8;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.per_channel_quant_i8.0";

#include "per_channel_device.inl"

Support check_storage(const Context &context, const Contract::Args &args) {
  if (!args.x.IsContiguous() || !args.packed.IsContiguous() || !args.scale.IsContiguous())
    return Support::No("MetaX per-channel INT8 needs contiguous operands");
  return Contract::validate(context, args, {}, true);
}

Support check_launch(const Context &context) {
  int ordinal = -1;
  mcCtx_t active{};
  if (mcGetDevice(&ordinal) != mcSuccess || ordinal != context.device.index() ||
      mcCtxGetCurrent(&active) != mcSuccess || !active)
    return Support::No("MetaX per-channel INT8 requires the current device context");
  if (context.stream) {
    mcCtx_t owner{};
    if (mcStreamGetCtx(static_cast<mcStream_t>(context.stream), &owner) != mcSuccess || owner != active)
      return Support::No("MetaX per-channel INT8 requires a stream in the current context");
  }
  return Support::Yes();
}

template <class T>
void launch(const Tensor &x, Tensor packed, Tensor scale, mcStream_t stream) {
  constexpr unsigned threads = 256;
  const auto blocks = static_cast<unsigned>(std::min<std::size_t>(x.size(0), 65535));
  Kernel<<<blocks, threads, 0, stream>>>(static_cast<const T *>(x.data()),
      static_cast<std::int8_t *>(packed.data()), static_cast<float *>(scale.data()), x.size(0), x.size(1));
}

class NativeQuant final : public PerChannelQuantI8 {
public:
  using PerChannelQuantI8::PerChannelQuantI8;

  static bool supports(const Tensor &x, const Tensor &packed, const Tensor &scale) {
    return bool(check_storage(Context(x.device()), {x, packed, scale}));
  }

  void operator()(const Tensor x, Tensor packed, Tensor scale) const override {
    Context context(x.device());
    context.stream = stream_;
    const auto valid = check_storage(context, {x, packed, scale});
    if (!valid)
      throw std::invalid_argument(valid.reason);
    if (!x.size(0))
      return;
    const auto owner = check_launch(context);
    if (!owner)
      throw std::invalid_argument(owner.reason);
    const auto stream = static_cast<mcStream_t>(stream_);
    switch (x.dtype()) {
      case DataType::kFloat16: launch<__half>(x, packed, scale, stream); break;
      case DataType::kBFloat16: launch<__maca_bfloat16>(x, packed, scale, stream); break;
      case DataType::kFloat32: launch<float>(x, packed, scale, stream); break;
      default: throw std::invalid_argument("unsupported MetaX per-channel INT8 dtype");
    }
    const auto status = mcPeekAtLastError();
    if (status != mcSuccess)
      throw std::runtime_error(mcGetErrorString(status));
  }
};

struct Mapping : compat::PerChannelQuantI8CanonicalMapping {
  static Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &) {
    const auto valid = check_storage(context, args);
    return !valid || !args.x.size(0) ? valid : check_launch(context);
  }
};

struct metax_i8_per_channel final {
  static void publish(sdk::Registry &registry);
};

void metax_i8_per_channel::publish(sdk::Registry &registry) {
  compat::add_overload<PerChannelQuantI8, NativeQuant, Mapping::Invocation>(
      registry, "PerChannelQuantI8", provider_id, device, 0);
  compat::add_canonical_native_view<PerChannelQuantI8, NativeQuant, Mapping>(
      registry, provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_i8_per_channel)
