#include <infini/ops/compat/generated.h>

#include "linked/torch/metax/ops/flash_attn_with_kvcache/flash_attn.h"

#include "../../../../common/linked_torch/flash_attn_with_kvcache_views.h"
#include "../../../../../providers/metax/maca/linked_kv_attention/submission.h"
#include "torch/metax/c10.h"


namespace infini::ops::linked::torch::metax {

struct FlashAttnKvcache : C10<Device::Type::kMetax> {
  static at::Tensor ScalarCacheLengths(const at::Tensor &q,int64_t batch,int64_t length) {
    return ::infini::ops::metax::linked_kv_attention::scalar_cache_lengths(q,batch,length);
  }
  static std::vector<at::Tensor> Call(
      at::Tensor& q, const at::Tensor& k_cache, const at::Tensor& v_cache,
      std::optional<const at::Tensor>& k, std::optional<const at::Tensor>& v,
      std::optional<const at::Tensor>& cache_seqlens,
      std::optional<const at::Tensor>& rotary_cos,
      std::optional<const at::Tensor>& rotary_sin,
      std::optional<const at::Tensor>& cache_batch_idx,
      std::optional<const at::Tensor>& cache_leftpad,
      std::optional<at::Tensor>& block_table,
      std::optional<at::Tensor>& alibi_slopes, std::optional<at::Tensor>& out,
      float softmax_scale, bool causal, int window_size_left,
      int window_size_right, float softcap, bool rotary_interleaved,
      int num_splits) {
    std::optional<at::Tensor> flash_attn_mars_ext;
    return ::infini::ops::metax::linked_kv_attention::submit(
        q, k_cache, v_cache, k, v, cache_seqlens, rotary_cos, rotary_sin,
        cache_batch_idx, cache_leftpad, block_table, alibi_slopes, out,
        softmax_scale, causal, window_size_left, window_size_right, softcap,
        rotary_interleaved, num_splits, flash_attn_mars_ext);
  }
  static void Finish(const std::vector<at::Tensor> &result,at::Tensor &out,
                     const std::optional<at::Tensor> &lse) {
    ::infini::ops::metax::linked_kv_attention::finish(result,out,lse,
        "Linked `flash_attn_with_kvcache` provider returned too few outputs.");
  }

};

}  // namespace infini::ops::linked::torch::metax

namespace infini::ops {

void Operator<FlashAttnWithKvcache, Device::Type::kMetax, 16>::operator()(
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
  using Delegate = linked::torch::FrozenMetaXFlashAttnWithKvcache<
      linked::torch::metax::FlashAttnKvcache>;
  if (!delegate_) {
    delegate_ = std::make_unique<Delegate>(
        q, k_cache, v_cache, k, v, rotary_cos, rotary_sin, cache_seqlens,
        cache_batch_idx, cache_leftpad, block_table, alibi_slopes,
        softmax_scale, causal, window_size, softcap, rotary_interleaved,
        num_splits, return_softmax_lse, out, softmax_lse);
  }
  delegate_->set_stream(stream_);
  (*delegate_)(q, k_cache, v_cache, k, v, rotary_cos, rotary_sin, cache_seqlens,
               cache_batch_idx, cache_leftpad, block_table, alibi_slopes,
               softmax_scale, causal, window_size, softcap, rotary_interleaved,
               num_splits, return_softmax_lse, out, softmax_lse);
}

void Operator<FlashAttnWithKvcache, Device::Type::kMetax, 16>::operator()(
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
  using Delegate = linked::torch::FrozenMetaXFlashAttnWithKvcache<
      linked::torch::metax::FlashAttnKvcache>;
  if (!delegate_) {
    delegate_ = std::make_unique<Delegate>(
        q, k_cache, v_cache, k, v, rotary_cos, rotary_sin, cache_seqlens,
        cache_batch_idx, cache_leftpad, block_table, alibi_slopes,
        softmax_scale, causal, window_size, softcap, rotary_interleaved,
        num_splits, return_softmax_lse, out, softmax_lse);
  }
  delegate_->set_stream(stream_);
  (*delegate_)(q, k_cache, v_cache, k, v, rotary_cos, rotary_sin, cache_seqlens,
               cache_batch_idx, cache_leftpad, block_table, alibi_slopes,
               softmax_scale, causal, window_size, softcap, rotary_interleaved,
               num_splits, return_softmax_lse, out, softmax_lse);
}

}  // namespace infini::ops

namespace {
using namespace infini::ops;
constexpr auto device=Device::Type::kMetax;
constexpr std::size_t slot=16;
constexpr char id[]="metax.flash_attention.linked.kv_cache";
using Native=Operator<FlashAttnWithKvcache,device,slot>;
void register_attention(sdk::Registry &registry) {

  compat::add_overload<FlashAttnWithKvcache,Native,compat::FlashAttnWithKvcacheOverload0>(registry,"FlashAttnWithKvcache",id,device,slot,compat::legacy_interface_only);
  compat::add_overload<FlashAttnWithKvcache,Native,compat::FlashAttnWithKvcacheOverload1>(registry,"FlashAttnWithKvcache",id,device,slot,compat::legacy_interface_only);
  compat::add_overload<FlashAttnWithKvcache,Native,compat::FlashAttnWithKvcacheOverload2>(registry,"FlashAttnWithKvcache",id,device,slot,compat::legacy_interface_only);
}
}
struct metax_linked_flash_kv_attention final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_attention(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, metax_linked_flash_kv_attention)
