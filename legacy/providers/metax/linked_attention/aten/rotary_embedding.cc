#include <infini/ops/compat/generated.h>

#include "stream.h"
#include "torch/ops/rotary_embedding/rotary_embedding.cc"

#include <limits>

namespace {
using namespace infini::ops;
constexpr std::size_t slot = 1;

template <Device::Type DeviceType>
using FrozenRotary = Operator<RotaryEmbedding, DeviceType, slot>;

template <Device::Type DeviceType>
class TypedRotary final : public FrozenRotary<DeviceType> {
public:
  using FrozenRotary<DeviceType>::FrozenRotary;

  void operator()(Tensor positions, Tensor query, std::optional<Tensor> key,
                  Tensor cache, int64_t head_size, bool is_neox,
                  int64_t offset, bool inverse) const override {
    compat::run_aten_alternate_on_stream<DeviceType>(this->stream_, query.device().index(),
        [&] {
          FrozenRotary<DeviceType>::operator()(positions, query, key, cache, head_size,
                                                is_neox, offset, inverse);
        });
  }
};

template <Device::Type DeviceType>
struct Mapping : compat::RotaryEmbeddingCanonicalMapping {
  static constexpr std::size_t default_implementation_index = DeviceType == Device::Type::kCpu ? slot : 0;

  static Support supports(const Context &context, const Contract::Args &args,
                          const Contract::Attrs &) {
    if (!args.positions.IsContiguous() || args.cos_sin_cache.stride(1) != 1)
      return Support::No("ATen RotaryEmbedding requires contiguous positions and cache columns");
    const auto check = [&](const Tensor &tensor) {
      if (tensor.stride(-1) != 1)
        return false;
      if (args.positions.ndim() == 1)
        return true;
      const auto stride = static_cast<std::size_t>(tensor.stride(1));
      const auto length = args.positions.size(1);
      return (!stride || length <= std::numeric_limits<std::size_t>::max() / stride) &&
             static_cast<std::size_t>(tensor.stride(0)) == length * stride;
    };
    if (!check(args.query) || (args.key && !check(*args.key)))
      return Support::No("ATen RotaryEmbedding requires contiguous head coordinates and uniform token strides");
    return compat::alternate_aten_context(context);
  }
};

template <Device::Type DeviceType>
void add_route(sdk::Registry &registry, const char *id) {
  compat::add_overload<RotaryEmbedding, FrozenRotary<DeviceType>, compat::RotaryEmbeddingOverload0>(
      registry, "RotaryEmbedding", id, DeviceType, slot, compat::legacy_interface_only);
  compat::add_canonical_native_view<RotaryEmbedding, TypedRotary<DeviceType>, Mapping<DeviceType>>(
      registry, id, DeviceType, slot, compat::legacy_interface_only);
}

void register_rotary(sdk::Registry &registry) {
  add_route<Device::Type::kCpu>(registry, "cpu.aten.rotary_embedding");
  add_route<Device::Type::kMetax>(registry, "metax.aten.rotary_embedding");
}
} // namespace

struct metax_linked_aten_alternate_rotary final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_rotary(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, metax_linked_aten_alternate_rotary)
