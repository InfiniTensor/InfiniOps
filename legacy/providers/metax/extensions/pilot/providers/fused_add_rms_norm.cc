#include "native/cuda/metax/ops/fused_add_rms_norm/kernel.h"
#include <infini/ops/compat/generated.h>

#include <limits>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.fused_add_rms_norm.0";
using Native = Operator<FusedAddRmsNorm, device>;

struct MetaXFusedAddRmsNormMapping : compat::FusedAddRmsNormCanonicalMapping {
  static Support supports(const Context &, const Contract::Args &args,
                          const Contract::Attrs &) {
    const auto &input = args.input;
    const auto &residual = args.residual;
    const auto &weight = args.weight;
    if (input.ndim() < 2 || !input.size(-1))
      return Support::No("MetaX fused residual RMS requires rank at least two and positive width");
    const auto rows = input.numel() / input.size(-1);
    if (!rows || rows > static_cast<std::size_t>(std::numeric_limits<int>::max()))
      return Support::No("MetaX fused residual RMS exceeds the launch row range");
    if (input.stride(-1) != 1 || residual.stride(-1) != 1 ||
        (weight && weight->stride(0) != 1))
      return Support::No("MetaX fused residual RMS requires contiguous normalized axes and weight");
    for (const auto *tensor : {&input, &residual}) {
      for (std::size_t i = 0; i + 2 < tensor->ndim(); ++i) {
        const auto stride = static_cast<std::size_t>(tensor->stride(i + 1));
        if ((stride && tensor->size(i + 1) > std::numeric_limits<std::size_t>::max() / stride) ||
            static_cast<std::size_t>(tensor->stride(i)) != tensor->size(i + 1) * stride)
          return Support::No("MetaX fused residual RMS requires uniformly strided rows");
      }
    }
    if (!input.data() || !residual.data() || (weight && !weight->data()))
      return Support::No("MetaX fused residual RMS preparation requires storage");
    return Support::Yes();
  }
};

struct metax_pilot_fused_add_rms_norm final {
  static void publish(sdk::Registry &registry);
};

void metax_pilot_fused_add_rms_norm::publish(sdk::Registry &registry) {
  compat::add_overload<FusedAddRmsNorm, Native, compat::FusedAddRmsNormOverload0>(
      registry, "FusedAddRmsNorm", provider_id, device, 0, compat::legacy_interface_only);
  compat::add_canonical_native_view<FusedAddRmsNorm, Native, MetaXFusedAddRmsNormMapping>(
      registry, provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, metax_pilot_fused_add_rms_norm)
