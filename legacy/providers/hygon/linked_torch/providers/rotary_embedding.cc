#include <infini/ops/compat/generated.h>

#include "../../../../../providers/hygon/dtk/aten_rotary_embedding/execution.h"
#include "torch/tensor_.h"

namespace {
using namespace infini::ops;
constexpr std::size_t slot = 1;

template <Device::Type DeviceType> class AtenRotary final : public RotaryEmbedding {
public:
  using RotaryEmbedding::RotaryEmbedding;

  void operator()(Tensor positions, Tensor query, std::optional<Tensor> key, Tensor cache,
                  std::int64_t, bool, std::int64_t, bool) const override {
    if (!num_tokens_)
      return;
    hygon::linked_torch::execute_packed_rotary_nonempty<true>(
        geometry_, head_size_, key.has_value(), [&] {
      return ToAtenTensor<DeviceType>(
        const_cast<void *>(positions.data()), positions_shape_, positions_strides_,
        positions_type_, device_index_);
    }, [&] {
      return ToAtenTensor<DeviceType>(
        query.data(), query_shape_, query_strides_, query_type_, device_index_);
    }, [&] {
      return ToAtenTensor<DeviceType>(
        const_cast<void *>(cache.data()), cos_sin_cache_shape_, cos_sin_cache_strides_,
        cos_sin_cache_type_, device_index_);
    }, [&] {
      return ToAtenTensor<DeviceType>(
          key->data(), key_shape_, key_strides_, query_type_, device_index_);
    });
  }

private:
  const cuda_style::RotaryGeometry geometry_{
      num_tokens_, static_cast<std::size_t>(rot_dim_), static_cast<std::size_t>(rope_dim_offset_),
      cos_sin_cache_strides_[0], {num_heads_, query_token_stride_, query_head_stride_},
      {num_kv_heads_, key_token_stride_, key_head_stride_}, is_neox_, inverse_};
};

template <Device::Type device>
void register_slot(sdk::Registry &registry, const char *id) {
  compat::add_overload<RotaryEmbedding, AtenRotary<device>, compat::RotaryEmbeddingOverload0>(
      registry, "RotaryEmbedding", id, device, slot, compat::legacy_interface_only);
}

void register_rotary(sdk::Registry &registry) {
  register_slot<Device::Type::kHygon>(registry, "hygon.aten.rotary_embedding");
#ifdef INFINIOPS_HYGON_FIXED_ATEN_PROFILE
  register_slot<Device::Type::kCpu>(registry, "cpu.aten.rotary_embedding");
#endif
}
} // namespace

struct hygon_aten_rotary_embedding final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_rotary(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, hygon_aten_rotary_embedding)
