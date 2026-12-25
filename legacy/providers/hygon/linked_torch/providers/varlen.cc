#include "linked/torch/hygon/ops/flash_attn_varlen_func/flash_attn.h"
#include "linked/torch/ops/flash_attn_varlen_func.h"
#include "torch/hygon/c10.h"
#include "../../../../../providers/hygon/dtk/linked_varlen_attention/submission.h"

#include <infini/ops/compat/generated.h>

namespace infini::ops {
namespace {
struct VarlenBackend : C10<Device::Type::kHygon> {
  static constexpr auto Call = hygon::linked_varlen_attention::submit;
};
} // namespace

void Operator<FlashAttnVarlenFunc, Device::Type::kHygon, 16>::operator()(
    const Tensor q, const Tensor k, const Tensor v, const Tensor cu_seqlens_q,
    const Tensor cu_seqlens_k, const std::optional<Tensor> alibi_slopes,
    const std::optional<Tensor> block_table, const int64_t max_seqlen_q,
    const int64_t max_seqlen_k, const double dropout_p,
    const std::optional<double> softmax_scale, const bool causal,
    const std::vector<int64_t> window_size, const double softcap,
    const bool deterministic, const bool return_attn_probs, Tensor out,
    std::optional<Tensor> softmax_lse, std::optional<Tensor> s_dmask) const {
  using Delegate = linked::torch::TorchFlashAttnVarlenFunc<
      VarlenBackend>;
  if (!delegate_) {
    delegate_ = std::make_unique<Delegate>(
        q, k, v, cu_seqlens_q, cu_seqlens_k, alibi_slopes, block_table,
        max_seqlen_q, max_seqlen_k, dropout_p, softmax_scale, causal,
        window_size, softcap, deterministic, return_attn_probs, out,
        softmax_lse, s_dmask);
  }
  delegate_->set_stream(stream_);
  (*delegate_)(q, k, v, cu_seqlens_q, cu_seqlens_k, alibi_slopes, block_table,
               max_seqlen_q, max_seqlen_k, dropout_p, softmax_scale, causal,
               window_size, softcap, deterministic, return_attn_probs, out,
               softmax_lse, s_dmask);
}

} // namespace infini::ops

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kHygon;
constexpr std::size_t slot = 16;
constexpr char id[] = "hygon.flash_attention.linked.varlen";
using Native = Operator<FlashAttnVarlenFunc, device, slot>;

void register_varlen(sdk::Registry &registry) {
  compat::add_overload<FlashAttnVarlenFunc, Native, compat::FlashAttnVarlenFuncOverload0>(
      registry, "FlashAttnVarlenFunc", id, device, slot, compat::legacy_interface_only);
  compat::add_overload<FlashAttnVarlenFunc, Native, compat::FlashAttnVarlenFuncOverload1>(
      registry, "FlashAttnVarlenFunc", id, device, slot, compat::legacy_interface_only);
}
} // namespace

struct hygon_linked_flash_varlen final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_varlen(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, hygon_linked_flash_varlen)
