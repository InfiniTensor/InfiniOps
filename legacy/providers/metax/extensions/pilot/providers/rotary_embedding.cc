#include "native/cuda/metax/ops/rotary_embedding/kernel.h"
#include <infini/ops/compat/generated.h>

#include <limits>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.rotary_embedding.0";
using Native = Operator<RotaryEmbedding, device>;

struct MetaXRotaryMapping : compat::RotaryEmbeddingCanonicalMapping {
  static Support supports(const Context &, const Contract::Args &args,
                          const Contract::Attrs &) {
    const auto &positions = args.positions;
    const auto &cache = args.cos_sin_cache;
    if (!positions.IsContiguous() || cache.stride(1) != 1 ||
        positions.numel() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
      return Support::No("MetaX RoPE requires contiguous positions and cache columns within the grid limit");

    const auto valid = [&](const Tensor &tensor) {
      if (tensor.stride(-1) != 1)
        return false;
      if (positions.ndim() == 2) {
        const auto stride = static_cast<std::size_t>(tensor.stride(1));
        if ((stride && positions.size(1) > std::numeric_limits<std::size_t>::max() / stride) ||
            static_cast<std::size_t>(tensor.stride(0)) != positions.size(1) * stride)
          return false;
      }
      return !positions.numel() || tensor.data();
    };
    if (!valid(args.query) || (args.key && !valid(*args.key)) ||
        (positions.numel() && (!positions.data() || (cache.size(1) && !cache.data()))))
      return Support::No("MetaX RoPE requires uniformly strided token storage");
    return Support::Yes();
  }
};

struct metax_pilot_rotary_embedding final {
  static void publish(sdk::Registry &registry);
};

void metax_pilot_rotary_embedding::publish(sdk::Registry &registry) {
  compat::add_overload<RotaryEmbedding, Native, compat::RotaryEmbeddingOverload0>(
      registry, "RotaryEmbedding", provider_id, device, 0, compat::legacy_interface_only);
  compat::add_canonical_native_view<RotaryEmbedding, Native, MetaXRotaryMapping>(
      registry, provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, metax_pilot_rotary_embedding)
