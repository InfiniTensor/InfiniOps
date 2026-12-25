#include "native/cuda/metax/ops/embedding/kernel.h"
#include <infini/ops/compat/generated.h>

#include <cstdint>
#include <limits>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.embedding.0";
using Native = Operator<Embedding, device>;

struct Mapping : compat::EmbeddingCanonicalMapping {
  static Support supports(const Context &, const Contract::Args &args,
                          const Contract::Attrs &attrs) {
    if (args.input.dtype() != DataType::kInt32 && args.input.dtype() != DataType::kInt64)
      return Support::No("MetaX Embedding requires signed indices");
    constexpr auto limit = std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
    if (args.input.numel() > limit ||
        (attrs.max_norm && (args.input.numel() > std::numeric_limits<std::int32_t>::max() ||
                            args.weight.size(0) > limit)))
      return Support::No("MetaX Embedding exceeds the kernel index range");
    return Support::Yes();
  }
};

struct metax_pilot_embedding final {
  static void publish(sdk::Registry &registry);
};

void metax_pilot_embedding::publish(sdk::Registry &registry) {
  compat::add_overload<Embedding, Native, compat::EmbeddingOverload0>(
      registry, "Embedding", provider_id, device, 0, compat::legacy_interface_only);
  compat::add_overload<Embedding, Native, compat::EmbeddingOverload1>(
      registry, "Embedding", provider_id, device, 0, compat::legacy_interface_only);
  compat::add_overload<Embedding, Native, compat::EmbeddingOverload2>(
      registry, "Embedding", provider_id, device, 0, compat::legacy_interface_only);
  compat::add_canonical_native_view<Embedding, Native, Mapping>(
      registry, provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_pilot_embedding)
