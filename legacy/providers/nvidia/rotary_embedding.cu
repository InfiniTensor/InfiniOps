#include "../../common/direct_registration.h"

#include "../../../providers/nvidia/cuda/rotary_embedding/submission.h"

namespace infini::ops {
namespace {
class NvidiaRotaryEmbedding final : public RotaryEmbedding {
public:
  using RotaryEmbedding::RotaryEmbedding;
  bool capture_safe() const override { return true; }

  void operator()(const Tensor positions, Tensor query, std::optional<Tensor> key,
                  const Tensor cache, std::int64_t, bool, std::int64_t, bool) const override {
    const cuda_style::RotaryGeometry geometry{
        num_tokens_, static_cast<Tensor::Size>(rot_dim_), static_cast<Tensor::Size>(rope_dim_offset_),
        cos_sin_cache_strides_[0], {num_heads_, query_token_stride_, query_head_stride_},
        {num_kv_heads_, key_token_stride_, key_head_stride_}, is_neox_, inverse_};
    nvidia_rotary::submit(static_cast<cudaStream_t>(stream_), geometry,
        query_type_, cos_sin_cache_type_, static_cast<const std::int64_t *>(positions.data()),
        query.data(), key ? key->data() : nullptr, cache.data());
  }
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_rotary_embedding_0(Registry &registry) {
#if INFINIOPS_NVIDIA_ROTARY_FUSED_GRAPH
  constexpr auto qualification = compat::legacy_fused_object;
#else
  constexpr auto qualification = compat::legacy_interface_only;
#endif
  compat::direct::nvidia_rotary_embedding_0<NvidiaRotaryEmbedding>::add(registry, qualification);
}
} // namespace sdk
} // namespace infini::ops
