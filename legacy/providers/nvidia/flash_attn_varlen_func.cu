#include <memory>

#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/nvidia/flashattention/attention/submission.h"

#define INFINI_NATIVE_VARLEN_ARGS                                            \
  const Tensor q, const Tensor k, const Tensor v, const Tensor cu_seqlens_q, \
      const Tensor cu_seqlens_k, const std::optional<Tensor> alibi_slopes,   \
      const std::optional<Tensor> block_table, const int64_t max_seqlen_q,   \
      const int64_t max_seqlen_k, const double dropout_p,                    \
      const std::optional<double> softmax_scale, const bool causal,          \
      const std::vector<int64_t> window_size, const double softcap,          \
      const bool deterministic, const bool return_attn_probs, Tensor out,    \
      std::optional<Tensor> softmax_lse, std::optional<Tensor> s_dmask
#define INFINI_NATIVE_VARLEN_VALUES                                 \
  q, k, v, cu_seqlens_q, cu_seqlens_k, alibi_slopes, block_table,   \
      max_seqlen_q, max_seqlen_k, dropout_p, softmax_scale, causal, \
      window_size, softcap, deterministic, return_attn_probs, out,  \
      softmax_lse, s_dmask

namespace infini::ops {
namespace {

// Inference-only rounded widths and vector layouts are checked by supports().
// Automatic selection leaves other configurations to an existing provider;
// construction failures propagate.
class NvidiaVarlenAttention
    : public FlashAttnVarlenFunc {
 public:
  static bool supports(INFINI_NATIVE_VARLEN_ARGS) {
    return supports_metadata(INFINI_NATIVE_VARLEN_VALUES) &&
           nvidia_flashattention::supports_device(q.device());
  }

  NvidiaVarlenAttention(INFINI_NATIVE_VARLEN_ARGS)
      : FlashAttnVarlenFunc(
            checked_q(INFINI_NATIVE_VARLEN_VALUES), k, v, cu_seqlens_q,
            cu_seqlens_k, alibi_slopes, block_table, max_seqlen_q, max_seqlen_k,
            dropout_p, softmax_scale, causal, window_size, softcap,
            deterministic, return_attn_probs, out, softmax_lse, s_dmask) {
    submission_.prepare(q, k, v, cu_seqlens_q, block_table, max_seqlen_q, max_seqlen_k,
                        softmax_scale, causal, window_size, out);
  }
  ~NvidiaVarlenAttention() override = default;
  using FlashAttnVarlenFunc::operator();

  void operator()(INFINI_NATIVE_VARLEN_ARGS) const override {
    if (!supports_metadata(INFINI_NATIVE_VARLEN_VALUES) || q.shape() != q_shape_ ||
        q.strides() != q_strides_ || k.shape() != k_shape_ ||
        k.strides() != k_strides_ || v.shape() != v_shape_ ||
        v.strides() != v_strides_ || out.shape() != out_shape_ ||
        out.strides() != out_strides_ ||
        cu_seqlens_q.shape() != cu_seqlens_q_shape_ ||
        cu_seqlens_q.strides() != cu_seqlens_q_strides_ ||
        cu_seqlens_k.shape() != cu_seqlens_k_shape_ ||
        cu_seqlens_k.strides() != cu_seqlens_k_strides_ ||
        (block_table ? Tensor::Shape{block_table->shape()} : Tensor::Shape{}) !=
            block_table_shape_ ||
        (block_table ? Tensor::Strides{block_table->strides()}
                     : Tensor::Strides{}) != block_table_strides_ ||
        q.device().index() != device_index_ || q.dtype() != q_dtype_ ||
        !submission_.matches_configuration(max_seqlen_q, max_seqlen_k, softmax_scale, causal, window_size))
      throw std::invalid_argument("native varlen Attention prepared metadata changed");
    submission_.run(static_cast<cudaStream_t>(stream_), workspace_, workspace_size_in_bytes_,
                    q, k, v, cu_seqlens_q, cu_seqlens_k, block_table, out);
  }

  // Graph callers must supply stable external workspace for the graph lifetime.
  bool capture_safe() const override { return true; }
  std::size_t workspace_size_in_bytes() const override {
    return submission_.workspace_size_in_bytes();
  }

 private:
  static Tensor checked_q(INFINI_NATIVE_VARLEN_ARGS) {
    if (!supports(INFINI_NATIVE_VARLEN_VALUES))
      throw std::invalid_argument(
          "unsupported native varlen Attention configuration");
    return q;
  }
  static bool supports_metadata(INFINI_NATIVE_VARLEN_ARGS) {
    return FlashAttnVarlenFunc::supports(INFINI_NATIVE_VARLEN_VALUES) &&
           !alibi_slopes && !return_attn_probs &&
           nvidia_flashattention::VarlenSubmission::supports_layout(q, k, v, cu_seqlens_q, cu_seqlens_k,
               block_table, max_seqlen_q, max_seqlen_k, window_size, out);
  }
  nvidia_flashattention::VarlenSubmission submission_;
};

}  // namespace

#undef INFINI_NATIVE_VARLEN_ARGS
#undef INFINI_NATIVE_VARLEN_VALUES

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_flash_attn_varlen_func_0(Registry &registry) {
  constexpr auto storage = compat::legacy_interface_only;
  constexpr auto id = "lm.native.nvidia.flash_attn_varlen_func.0";
  compat::add_overload<FlashAttnVarlenFunc, NvidiaVarlenAttention, compat::FlashAttnVarlenFuncOverload0>(
      registry, "FlashAttnVarlenFunc", id, Device::Type::kNvidia, 0, storage);
  compat::add_overload<FlashAttnVarlenFunc, NvidiaVarlenAttention, compat::FlashAttnVarlenFuncOverload1>(
      registry, "FlashAttnVarlenFunc", id, Device::Type::kNvidia, 0, storage);
}
} // namespace sdk
} // namespace infini::ops
