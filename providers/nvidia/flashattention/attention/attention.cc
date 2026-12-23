#include <infini/ops/contracts/attention_with_kv_cache.h>
#include <infini/ops/contracts/flash_attn_varlen_func.h>

#include "submission.h"

#include <cmath>
#include <limits>

namespace {
using namespace infini::ops;
using namespace infini::ops::nvidia_flashattention;
using Kv = contracts::FlashAttnWithKvcache;
using Varlen = contracts::FlashAttnVarlenFunc;
constexpr auto device = Device::Type::kNvidia;

bool reduced(DataType dtype) {
  return dtype == DataType::kFloat16 || dtype == DataType::kBFloat16;
}

bool supported_scale(std::optional<double> scale) {
  return !scale || std::abs(*scale) <= std::numeric_limits<float>::max();
}

bool supported_window(const std::vector<std::int64_t> &window) {
  return window.size() == 2 &&
         ((window[0] == -1 && window[1] == -1) ||
          (window[0] >= 0 && window[0] <= std::numeric_limits<int>::max() - 127 && window[1] == 0));
}

Support qualify_varlen(const Context &ctx, const Varlen::Args &a, const Varlen::Attrs &attrs) {
#ifdef INFINIOPS_NVIDIA_FLASHATTENTION_FROZEN_PROFILE
  if (a.softmax_lse)
    return Support::No("frozen Varlen does not expose saved LSE");
#endif
  if (a.alibi_slopes || (a.softmax_lse && (a.block_table || !a.softmax_lse->IsContiguous())) ||
      !reduced(a.q.dtype()) ||
      !supported_scale(attrs.softmax_scale) ||
      (a.block_table && (!a.block_table->IsContiguous() || a.k.size(1) % 256)) ||
      !VarlenSubmission::supports_layout(a.q, a.k, a.v, a.cu_seqlens_q, a.cu_seqlens_k,
          a.block_table, attrs.max_seqlen_q, attrs.max_seqlen_k, attrs.window_size, a.out) ||
      !supports_device(ctx.device))
    return Support::No("FlashAttention varlen requires SM80+, reduced precision and the pinned inference layout");
  return Support::Yes();
}

Support qualify_kv(const Context &, const Kv::Args &a, const Kv::Attrs &attrs) {
  if (a.k || a.v || a.rotary_cos || a.rotary_sin || a.cache_batch_idx || a.cache_leftpad ||
      a.alibi_slopes || a.softmax_lse || !reduced(a.q.dtype()) ||
      !supported_scale(attrs.softmax_scale) || !supported_window(attrs.window_size) ||
      attrs.softcap != 0.0 || attrs.num_splits > 128 ||
      attrs.logical_kv_upper_bound > std::numeric_limits<int>::max() - 127 ||
      (a.block_table && (!a.block_table->IsContiguous() || a.k_cache.size(1) % 256)) ||
      !KvSubmission::supports_layout(a.q, a.k_cache, a.v_cache, a.cache_seqlens, a.block_table, a.out))
    return Support::No("FlashAttention KV requires SM80+, reduced precision and the pinned read-only cache layout");
  return Support::Yes();
}

class VarlenPlan final : public sdk::Implementation<Varlen> {
 public:
  VarlenPlan(const Varlen::Args &a, const Varlen::Attrs &attrs)
      : saved_lse_(a.softmax_lse.has_value()) {
    submission_.prepare(a.q, a.k, a.v, a.cu_seqlens_q, a.block_table, attrs.max_seqlen_q,
                        attrs.max_seqlen_k, attrs.softmax_scale, attrs.causal, attrs.window_size, a.out);
  }
  std::size_t workspace_size_in_bytes() const override { return saved_lse_ ? 0 : submission_.workspace_size_in_bytes(); }
  bool capture_safe() const override { return true; }
  void execute(const Context &ctx, const Varlen::Args &a, const Varlen::Attrs &) override {
    submission_.run(static_cast<cudaStream_t>(ctx.stream), ctx.workspace, ctx.workspace_size_in_bytes,
                    a.q, a.k, a.v, a.cu_seqlens_q, a.cu_seqlens_k, a.block_table, a.out,
                    a.softmax_lse ? &*a.softmax_lse : nullptr);
  }
 private:
  bool saved_lse_;
  VarlenSubmission submission_;
};

class KvPlan final : public sdk::Implementation<Kv> {
 public:
  KvPlan(const Kv::Args &a, const Kv::Attrs &attrs) {
    submission_.prepare(a.q, a.k_cache, a.v_cache, a.cache_seqlens, a.block_table,
                        attrs.softmax_scale, attrs.causal, attrs.window_size, attrs.num_splits,
                        a.out, attrs.logical_kv_upper_bound);
  }
  std::size_t workspace_size_in_bytes() const override { return submission_.workspace_size_in_bytes(); }
  bool capture_safe() const override { return true; }
  void execute(const Context &ctx, const Kv::Args &a, const Kv::Attrs &) override {
    submission_.run(static_cast<cudaStream_t>(ctx.stream), ctx.workspace, ctx.workspace_size_in_bytes,
                    a.q, a.k_cache, a.v_cache, a.cache_seqlens, a.block_table, a.out);
  }
 private:
  KvSubmission submission_;
};

void register_flash(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_FLASH_TRAINING
  register_varlen_backward(registry);
#endif
#ifdef INFINIOPS_NVIDIA_FLASHATTENTION_FROZEN_PROFILE
  const auto varlen_id = std::string("lm.native.nvidia.flash_attn_varlen_func.0:") + Varlen::hash;
  const auto kv_id = std::string("lm.native.nvidia.flash_attn_with_kvcache.0:") + Kv::hash;
#else
  const std::string varlen_id = "nvidia.flashattention.flash_attn_varlen_func";
  const std::string kv_id = "nvidia.flashattention.attention_with_kv_cache";
#endif
  registry.add<Varlen>({varlen_id, Varlen::hash, qualify_varlen,
      [](const Context &, const Varlen::Args &a, const Varlen::Attrs &attrs) {
        return std::make_unique<VarlenPlan>(a, attrs);
      }, device});
  registry.add<Kv>({kv_id, Kv::hash, qualify_kv,
      [](const Context &, const Kv::Args &a, const Kv::Attrs &attrs) {
        return std::make_unique<KvPlan>(a, attrs);
      }, device});
#ifdef INFINIOPS_NVIDIA_FLASHATTENTION_FROZEN_PROFILE
  registry.set_default<Varlen>(device, varlen_id);
  registry.set_default<Kv>(device, kv_id);
#endif
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(nvidia_flashattention_attention, register_flash)
