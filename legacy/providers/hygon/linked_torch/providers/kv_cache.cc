#include "linked/torch/hygon/ops/flash_attn_with_kvcache/flash_attn.h"
#include "linked/torch/ops/flash_attn_with_kvcache.h"
#include "torch/hygon/c10.h"
#include "../../../../../providers/hygon/dtk/linked_kv_attention/submission.h"

#include <infini/ops/compat/generated.h>

namespace infini::ops {
namespace {
struct KvBackend : C10<Device::Type::kHygon> {
  static constexpr auto Call = hygon::linked_kv_attention::submit;
};

template <class... Args>
void run_kv_attention(std::unique_ptr<FlashAttnWithKvcache> &delegate,
                      void *stream, const Args &...args) {
  using Delegate = linked::torch::TorchFlashAttnWithKvcache<KvBackend>;
  if (!delegate)
    delegate = std::make_unique<Delegate>(args...);
  delegate->set_stream(stream);
  (*delegate)(args...);
}
} // namespace

void Operator<FlashAttnWithKvcache, Device::Type::kHygon, 16>::operator()(
    const Tensor q, Tensor k_cache, Tensor v_cache,
    const std::optional<Tensor> k, const std::optional<Tensor> v,
    const std::optional<Tensor> rotary_cos,
    const std::optional<Tensor> rotary_sin, const int64_t cache_seqlens,
    const std::optional<Tensor> cache_batch_idx,
    const std::optional<Tensor> cache_leftpad,
    const std::optional<Tensor> block_table,
    const std::optional<Tensor> alibi_slopes,
    const std::optional<double> softmax_scale, const bool causal,
    const std::vector<int64_t> window_size, const double softcap,
    const bool rotary_interleaved, const int64_t num_splits,
    const bool return_softmax_lse, Tensor out,
    std::optional<Tensor> softmax_lse) const {
  run_kv_attention(delegate_, stream_, q, k_cache, v_cache, k, v, rotary_cos,
                   rotary_sin, cache_seqlens, cache_batch_idx, cache_leftpad,
                   block_table, alibi_slopes, softmax_scale, causal, window_size,
                   softcap, rotary_interleaved, num_splits, return_softmax_lse,
                   out, softmax_lse);
}

void Operator<FlashAttnWithKvcache, Device::Type::kHygon, 16>::operator()(
    const Tensor q, Tensor k_cache, Tensor v_cache,
    const std::optional<Tensor> k, const std::optional<Tensor> v,
    const std::optional<Tensor> rotary_cos,
    const std::optional<Tensor> rotary_sin,
    const std::optional<Tensor> cache_seqlens,
    const std::optional<Tensor> cache_batch_idx,
    const std::optional<Tensor> cache_leftpad,
    const std::optional<Tensor> block_table,
    const std::optional<Tensor> alibi_slopes,
    const std::optional<double> softmax_scale, const bool causal,
    const std::vector<int64_t> window_size, const double softcap,
    const bool rotary_interleaved, const int64_t num_splits,
    const bool return_softmax_lse, Tensor out,
    std::optional<Tensor> softmax_lse) const {
  run_kv_attention(delegate_, stream_, q, k_cache, v_cache, k, v, rotary_cos,
                   rotary_sin, cache_seqlens, cache_batch_idx, cache_leftpad,
                   block_table, alibi_slopes, softmax_scale, causal, window_size,
                   softcap, rotary_interleaved, num_splits, return_softmax_lse,
                   out, softmax_lse);
}
} // namespace infini::ops

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kHygon;
constexpr std::size_t slot = 16;
constexpr char id[] = "hygon.flash_attention.linked.kv_cache";
using Native = Operator<FlashAttnWithKvcache, device, slot>;

void register_kv_attention(sdk::Registry &registry) {
  compat::add_overload<FlashAttnWithKvcache, Native, compat::FlashAttnWithKvcacheOverload0>(
      registry, "FlashAttnWithKvcache", id, device, slot, compat::legacy_interface_only);
  compat::add_overload<FlashAttnWithKvcache, Native, compat::FlashAttnWithKvcacheOverload1>(
      registry, "FlashAttnWithKvcache", id, device, slot, compat::legacy_interface_only);
  compat::add_overload<FlashAttnWithKvcache, Native, compat::FlashAttnWithKvcacheOverload2>(
      registry, "FlashAttnWithKvcache", id, device, slot, compat::legacy_interface_only);
}
} // namespace

struct hygon_linked_flash_kv_attention final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_kv_attention(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, hygon_linked_flash_kv_attention)
