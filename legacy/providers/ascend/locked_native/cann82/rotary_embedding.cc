#include "../../../../../providers/ascend/aclnn/rotary_embedding/submission.h"
#include <infini/ops/compat/generated.h>

#include <stdexcept>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kAscend;
constexpr char provider_id[] = "pilot.ascend.rotary_embedding.0";
class Native final : public RotaryEmbedding {
public:
  Native(const Tensor positions, Tensor query, std::optional<Tensor> key,
         const Tensor cos_sin_cache, int64_t head_size, bool is_neox,
         int64_t rope_dim_offset = 0, bool inverse = false)
      : RotaryEmbedding(positions, query, key, cos_sin_cache, head_size, is_neox,
                        rope_dim_offset, inverse) {
    assert(rope_dim_offset_ == 0 && !inverse_ && rot_dim_ <= head_size_ &&
           (!is_neox_ || rot_dim_ == head_size_) &&
           "Ascend `RotaryEmbedding` supports full-dimension forward "
           "NeoX/GPT-J rotation and partial-prefix forward GPT-J rotation");
    assert(cos_sin_cache_type_ == query_type_ &&
           "Ascend `RotaryEmbedding` requires cache and query dtypes to "
           "match");
    assert(cos_sin_cache.IsContiguous() &&
           "Ascend `RotaryEmbedding` requires a contiguous cache tensor");

    submission_.emplace(positions, query, key, cos_sin_cache,
        ascend::aclnn::RotaryGeometry{static_cast<int64_t>(num_tokens_), head_size_, rot_dim_,
          num_heads_, num_kv_heads_, query_token_stride_, key_token_stride_,
          query_head_stride_, key_head_stride_, is_neox_});
  }

  void operator()(const Tensor positions, Tensor query, std::optional<Tensor> key,
                  const Tensor cos_sin_cache, int64_t, bool, int64_t, bool) const override {
    submission_->Run(positions, query, key, cos_sin_cache, static_cast<aclrtStream>(stream_));
  }

private:
  std::optional<ascend::aclnn::RotarySubmission<false>> submission_;
};

void register_rotary(sdk::Registry &registry) {
  compat::add_overload<RotaryEmbedding, Native, compat::RotaryEmbeddingOverload0>(
      registry, "RotaryEmbedding", provider_id, device, 0, compat::legacy_interface_only);
}
} // namespace

struct pilot_ascend_cann82_rotary_embedding final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_rotary(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, pilot_ascend_cann82_rotary_embedding)
