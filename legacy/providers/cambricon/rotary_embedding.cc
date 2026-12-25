#include <infini/ops/compat/generated.h>

#include "../../../providers/cambricon/bang/rotary_embedding/submission.h"

namespace infini::ops {

template <>
class Operator<RotaryEmbedding, Device::Type::kCambricon> : public RotaryEmbedding {
public:
  Operator(const Tensor positions, Tensor query, std::optional<Tensor> key,
           const Tensor cache, std::int64_t head_size, bool is_neox,
           std::int64_t offset = 0, bool inverse = false)
      : RotaryEmbedding(positions, query, key, cache, head_size, is_neox, offset, inverse),
        submission_(query.device()) {}

  void operator()(const Tensor positions, Tensor query, std::optional<Tensor> key,
                  const Tensor cache, std::int64_t, bool, std::int64_t, bool) const override {
    if (num_tokens_ == 0)
      return;
    const bool batched = positions_ndim_ == 2;
    const cambricon::RotaryGeometry geometry{
        num_tokens_, batched ? positions_shape_[1] : num_tokens_,
        static_cast<std::size_t>(rot_dim_), static_cast<std::size_t>(rope_dim_offset_),
        cos_sin_cache_strides_[0],
        {num_heads_, batched ? query_strides_[0] : 0, query_token_stride_, query_head_stride_},
        {num_kv_heads_, batched && key ? key_strides_[0] : 0, key_token_stride_, key_head_stride_},
        is_neox_, inverse_};
    submission_.run(stream_, geometry, query_type_, cos_sin_cache_type_, positions, query, key, cache);
  }

private:
  cambricon::RotarySubmission submission_;
};
} // namespace infini::ops

namespace {
using namespace infini::ops;

void register_rotary_embedding(sdk::Registry &registry) {
  constexpr auto device = Device::Type::kCambricon;
  using Native = Operator<RotaryEmbedding, device>;
  compat::add_overload<RotaryEmbedding, Native, compat::RotaryEmbeddingOverload0>(
      registry, "RotaryEmbedding", "pilot.cambricon.rotary_embedding.0",
      device, 0, compat::legacy_interface_only);
}
} // namespace

struct pilot_cambricon_rotary_embedding final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_rotary_embedding(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_cambricon_rotary_embedding)
