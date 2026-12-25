#include <infini/ops/compat/generated.h>

#include "../../../../../providers/metax/maca/aten_rotary_embedding/submission.h"

namespace {
using namespace infini::ops;
constexpr std::size_t slot = 1;

metax::AtenRotaryView binding(const Tensor &tensor, const Tensor::Shape &shape,
                             const Tensor::Strides &strides, DataType dtype) {
  return {tensor.data(), {shape.data(), shape.size()}, {strides.data(), strides.size()}, dtype};
}

template <Device::Type DeviceType> class AtenRotary final : public RotaryEmbedding {
public:
  using RotaryEmbedding::RotaryEmbedding;

  void operator()(Tensor positions, Tensor query, std::optional<Tensor> key,
                  Tensor cache, int64_t, bool, int64_t, bool) const override {
    std::optional<metax::AtenRotaryView> key_view;
    if (key)
      key_view.emplace(binding(*key, key_shape_, key_strides_, query_type_));
    metax::submit_aten_rotary<DeviceType>(device_index_, geometry_, head_size_,
        binding(positions, positions_shape_, positions_strides_, positions_type_),
        binding(query, query_shape_, query_strides_, query_type_), key_view,
        binding(cache, cos_sin_cache_shape_, cos_sin_cache_strides_, cos_sin_cache_type_));
  }

private:
  const cuda_style::RotaryGeometry geometry_{
      num_tokens_, static_cast<std::size_t>(rot_dim_), static_cast<std::size_t>(rope_dim_offset_),
      cos_sin_cache_strides_[0], {num_heads_, query_token_stride_, query_head_stride_},
      {num_kv_heads_, key_token_stride_, key_head_stride_}, is_neox_, inverse_};
};

template <Device::Type DeviceType>
void add_route(sdk::Registry &registry, const char *id) {
  compat::add_overload<RotaryEmbedding, AtenRotary<DeviceType>, compat::RotaryEmbeddingOverload0>(
      registry, "RotaryEmbedding", id, DeviceType, slot, compat::legacy_interface_only);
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
