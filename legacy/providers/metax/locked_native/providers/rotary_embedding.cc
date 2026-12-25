#include <infini/ops/compat/generated.h>

#include "../../../../../providers/metax/maca/rotary_embedding/submission.h"

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;
constexpr char provider_id[] = "pilot.metax.rotary_embedding.0";

class MetaXRotaryEmbedding final : public RotaryEmbedding {
public:
  using RotaryEmbedding::RotaryEmbedding;

  void operator()(Tensor positions, Tensor query, std::optional<Tensor> key,
                  Tensor cache, int64_t, bool, int64_t, bool) const override {
    metax::submit_rotary_embedding(
        stream_, geometry_, query_type_, cos_sin_cache_type_,
        static_cast<const std::int64_t *>(positions.data()), query.data(),
        key ? key->data() : nullptr, cache.data());
  }

private:
  const cuda_style::RotaryGeometry geometry_{
      num_tokens_, static_cast<std::size_t>(rot_dim_), static_cast<std::size_t>(rope_dim_offset_),
      cos_sin_cache_strides_[0], {num_heads_, query_token_stride_, query_head_stride_},
      {num_kv_heads_, key_token_stride_, key_head_stride_}, is_neox_, inverse_};
};

void register_rotary(sdk::Registry &registry) {
  compat::add_overload<RotaryEmbedding, MetaXRotaryEmbedding, compat::RotaryEmbeddingOverload0>(
      registry, "RotaryEmbedding", provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace
struct metax_pilot_rotary_embedding final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_rotary(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, metax_pilot_rotary_embedding)
