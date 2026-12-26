#ifdef INFINIOPS_NVIDIA_FLASH_TRAINING
#include <infini/ops/contracts/flash_attn_varlen_backward.h>
#endif
#include <infini/ops/rules/unary_pointwise_v1.h>
#include "../../cuda/plan_metadata.h"
#include "submission.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "flash_common.h"
#include "flash_head_dim.h"
#include "flash_limits.h"
#include "flash_workspace.h"
#include "infini_flash_cuda.h"

namespace infini::ops::nvidia_flashattention {
namespace {

using nvidia_flashattention::DeviceScope;
using nvidia_flashattention::plain_layout;
using nvidia_flashattention::vector_aligned;

// Rebinding can put a live view inside an otherwise valid external workspace.
// Check the exact range used by this plan, including gaps in strided views.
void check_workspace(void *workspace, std::size_t bytes,
                     std::initializer_list<const Tensor *> tensors) {
  const auto begin = reinterpret_cast<std::uintptr_t>(workspace);
  constexpr auto limit = std::numeric_limits<std::uintptr_t>::max();
  if (bytes > limit - begin)
    throw std::invalid_argument("packed attention workspace address overflow");
  for (const auto *t : tensors) {
    if (!t) continue;
    const auto addr = reinterpret_cast<std::uintptr_t>(t->data());
    std::size_t span = 0;
    if (!rules::unary_detail::byte_span(*t, span) || span > limit - addr ||
        (addr < begin + bytes && begin < addr + span))
      throw std::invalid_argument("invalid or overlapping packed attention workspace");
  }
}

bool int_aligned(Tensor t) {
  return !t.data() ||
         reinterpret_cast<std::uintptr_t>(t.data()) % alignof(int) == 0;
}

std::size_t checked_product(std::initializer_list<std::size_t> sizes) {
  std::size_t result = 1;
  for (auto size : sizes) {
    if (size && result > std::numeric_limits<std::size_t>::max() / size)
      throw std::overflow_error("native varlen Attention scratch overflow");
    result *= size;
  }
  return result;
}

}  // namespace

struct VarlenSubmission::Impl {
  infini_ops_flash::Flash_fwd_params params{};
  std::size_t workspace_bytes = 0;
  std::size_t lse_offset = 0;
  std::optional<double> scale;
  bool requested_causal;
  std::array<int64_t, 2> requested_window;
  bool paged;
  int64_t max_q, max_k;
};

bool supports_device(const Device &device) {
  int major = 0;
  return device.type() == Device::Type::kNvidia &&
         cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device.index()) == cudaSuccess &&
         major >= 8;
}

bool VarlenSubmission::supports_layout(
    const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &cu_seqlens_q,
    const Tensor &cu_seqlens_k, const std::optional<Tensor> &block_table,
    std::int64_t max_seqlen_q, std::int64_t max_seqlen_k,
    const std::vector<std::int64_t> &window_size, const Tensor &out) {
  const bool paged = block_table.has_value();
  if (!plain_layout(q, 3) || !plain_layout(out, 3) ||
      !plain_layout(k, paged ? 4 : 3) || !plain_layout(v, paged ? 4 : 3) ||
      !nvidia_flashattention::head_dim_bin(q.size(2)) ||
      q.device().type() != Device::Type::kNvidia || !vector_aligned(q) ||
      !vector_aligned(k) || !vector_aligned(v) || !vector_aligned(out) ||
      !plain_layout(cu_seqlens_q, 1) || !plain_layout(cu_seqlens_k, 1) ||
      // The pinned launch grid uses batch and query heads for y and z.
      cu_seqlens_q.size(0) - 1 > 65535 || q.size(1) > 65535 ||
      !int_aligned(cu_seqlens_q) || !int_aligned(cu_seqlens_k) ||
      max_seqlen_q > kMaxLength || max_seqlen_k > kMaxLength ||
      max_seqlen_q > q.size(0) ||
      !supported_window(window_size))
    return false;
#ifdef INFINIOPS_NVIDIA_FLASH_RESTRICTED
  if (!built_variant(head_dim_bin(q.size(2)), q.dtype())) return false;
#endif
  if (paged) {
    if (!plain_layout(*block_table, 2) || !int_aligned(*block_table) ||
        block_table->size(1) > kMaxLength / k.size(1) ||
        max_seqlen_k > block_table->size(1) * k.size(1))
      return false;
  } else if (max_seqlen_k > k.size(0)) {
    return false;
  }
  return true;
}

void VarlenSubmission::prepare(const Tensor &q, const Tensor &k, const Tensor &v,
    const Tensor &cu_seqlens_q, const std::optional<Tensor> &block_table,
    std::int64_t max_seqlen_q, std::int64_t max_seqlen_k, std::optional<double> softmax_scale,
    bool causal, const std::vector<std::int64_t> &window_size, const Tensor &out) {
  const auto device_index = q.device().index();
  DeviceScope device(device_index);
  int major;
  INFINI_FLASH_CUDA_CHECK(cudaDeviceGetAttribute(
      &major, cudaDevAttrComputeCapabilityMajor, device_index));
  if (major < 8)
    throw std::invalid_argument("native varlen Attention requires SM80+");
  auto state = std::make_shared<Impl>();
  state->scale = softmax_scale;
  state->requested_causal = causal;
  state->requested_window = {window_size[0], window_size[1]};
  state->paged = block_table.has_value();
  state->max_q = max_seqlen_q;
  state->max_k = max_seqlen_k;
  auto& p = state->params;
  // Follow pinned flash_api.cpp set_params_fprop and mha_varlen_fwd. The
  // upstream single-token GQA reshape is an optional optimization, omitted.
  p.b = cu_seqlens_q.size(0) - 1;
  p.h = q.size(1);
  p.h_k = k.size(k.ndim() - 2);
  p.h_h_k_ratio = p.h / p.h_k;
  p.d = q.size(2);
  p.d_rounded = nvidia_flashattention::head_dim_bin(p.d);
  p.seqlen_q = max_seqlen_q;
  p.seqlen_k = max_seqlen_k;
  p.seqlen_q_rounded = rounded_length(p.seqlen_q);
  p.seqlen_k_rounded = rounded_length(p.seqlen_k);
  p.total_q = q.size(0);
  p.q_row_stride = q.stride(0);
  p.q_head_stride = q.stride(1);
  p.k_row_stride = k.stride(k.ndim() - 3);
  p.k_head_stride = k.stride(k.ndim() - 2);
  p.v_row_stride = v.stride(v.ndim() - 3);
  p.v_head_stride = v.stride(v.ndim() - 2);
  p.o_row_stride = out.stride(0);
  p.o_head_stride = out.stride(1);
  p.k_batch_stride = state->paged ? k.stride(0) : 0;
  p.v_batch_stride = state->paged ? v.stride(0) : 0;
  p.block_table_batch_stride = state->paged ? block_table->stride(0) : 0;
  p.page_block_size = state->paged ? k.size(1) : 1;
  p.is_bf16 = q.dtype() == DataType::kBFloat16;
  const float scale = static_cast<float>(
      softmax_scale.value_or(1.0 / std::sqrt(static_cast<double>(p.d))));
  if (!std::isfinite(scale))
    throw std::invalid_argument("nonfinite varlen Attention scale");
  p.scale_softmax = scale;
  p.scale_softmax_log2 = scale * M_LOG2E;
  p.p_dropout = p.rp_dropout = 1.f;
  p.p_dropout_in_uint8_t = 255;
  p.scale_softmax_rp_dropout = scale;
  const bool finite_window = window_size[0] >= 0;
  // FA's causal specialization ignores the left bound. Finite causal windows
  // must use its existing local specialization, including single-token Q.
  p.is_causal = !finite_window && causal && max_seqlen_q != 1;
  p.window_size_left = finite_window ? static_cast<int>(window_size[0])
                                     : (p.is_causal ? max_seqlen_k : -1);
  p.window_size_right = finite_window ? 0 : (p.is_causal ? 0 : -1);
  p.is_seqlens_k_cumulative = true;
  p.unpadded_lse = true;
  p.num_splits = 0;  // Paged KV still uses upstream split-KV kernel, one split.
  nvidia_flashattention::WorkspaceLayout layout;
  state->lse_offset = layout.append(
      checked_product({static_cast<std::size_t>(p.h),
                       static_cast<std::size_t>(p.total_q), sizeof(float)}));
  state->workspace_bytes = layout.required();
  impl_ = std::move(state);
}

std::size_t VarlenSubmission::workspace_size_in_bytes() const {
  return impl_->workspace_bytes;
}

bool VarlenSubmission::matches_configuration(std::int64_t max_q, std::int64_t max_k,
    std::optional<double> scale, bool causal, const std::vector<std::int64_t> &window) const {
  return impl_->scale == scale && impl_->requested_causal == causal && window.size() == 2 &&
         window[0] == impl_->requested_window[0] && window[1] == impl_->requested_window[1] &&
         max_q == impl_->max_q && max_k == impl_->max_k;
}

void VarlenSubmission::run(cudaStream_t stream, void *workspace, std::size_t available,
    const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &cu_seqlens_q,
    const Tensor &cu_seqlens_k, const std::optional<Tensor> &block_table, const Tensor &out,
    const Tensor *saved_lse) const {
  const auto device_index = q.device().index();
  DeviceScope device(device_index);
  if (!nvidia::PlanMetadata::accepts(stream))
    throw std::invalid_argument("packed attention stream context mismatch");
  auto p = impl_->params;
  std::optional<WorkspaceLease> scratch;
  if (saved_lse) {
    p.softmax_lse_ptr = const_cast<void *>(saved_lse->data());
  } else {
    if (workspace)
      check_workspace(workspace, impl_->workspace_bytes,
                      {&q, &k, &v, &cu_seqlens_q, &cu_seqlens_k, &out,
                       block_table ? &*block_table : nullptr});
    scratch.emplace(workspace, available, impl_->workspace_bytes, stream, device_index);
    p.softmax_lse_ptr = static_cast<std::byte *>(scratch->data()) + impl_->lse_offset;
  }
  p.q_ptr = const_cast<void*>(q.data());
  p.k_ptr = const_cast<void*>(k.data());
  p.v_ptr = const_cast<void*>(v.data());
  p.o_ptr = const_cast<void *>(out.data());
  // The pinned FA parameter ABI uses mutable pointers, but inference reads
  // cumulative lengths and the page table without modifying them.
  p.cu_seqlens_q =
      const_cast<int*>(static_cast<const int*>(cu_seqlens_q.data()));
  p.cu_seqlens_k =
      const_cast<int*>(static_cast<const int*>(cu_seqlens_k.data()));
  p.block_table =
      block_table
          ? const_cast<int*>(static_cast<const int*>(block_table->data()))
          : nullptr;
  // Pinned flash_api.cpp forces split-KV for paged KV; non-split kernels do
  // not read block_table. This one-split case needs no accumulation scratch.
  if (impl_->paged)
    nvidia_flashattention::launch_splitkv(p, stream);
  else
    nvidia_flashattention::launch_varlen(p, stream);
  if (scratch) scratch->finish();
}

#ifdef INFINIOPS_NVIDIA_FLASH_TRAINING
namespace {
using Backward = contracts::FlashAttnVarlenBackward;
using BwdParams = infini_ops_flash::Flash_bwd_params;

// Rebinding validates tensor metadata. The caller supplies valid device prefix sums.
// Grouped heads use plan-owned offsets into per-call external scratch.
Support qualify_backward(const Context &ctx, const Backward::Args &a,
                         const Backward::Attrs &at) {
  constexpr auto limit = std::size_t(std::numeric_limits<int>::max());
  const auto batch = a.cu_seqlens_q.size(0) - 1;
  if (!a.k.size(0) ||
      at.window_size[0] != -1 || at.window_size[1] != -1 ||
      (at.softmax_scale && std::abs(*at.softmax_scale) > std::numeric_limits<float>::max()) ||
      (a.q.dtype() != DataType::kBFloat16 && a.q.dtype() != DataType::kFloat16) ||
      !VarlenSubmission::supports_layout(a.q, a.k, a.v, a.cu_seqlens_q, a.cu_seqlens_k,
         std::nullopt, at.max_seqlen_q, at.max_seqlen_k, at.window_size, a.out) ||
      !supports_device(ctx.device))
    return Support::No("unsupported packed FlashAttention backward geometry");
  if (!a.softmax_lse.IsContiguous() || (a.softmax_lse.data() &&
      reinterpret_cast<std::uintptr_t>(a.softmax_lse.data()) % alignof(float)))
    return Support::No("packed backward requires contiguous FP32 LSE");
  for (auto *t : {&a.grad_out, &a.dq, &a.dk, &a.dv})
    if (!plain_layout(*t, 3) || !vector_aligned(*t))
      return Support::No("invalid packed backward gradient layout");
  // FA uses signed 32-bit products even for strided views. Its largest
  // backward tile spans 128 rows, including the increments in reverse order.
  for (const auto *t : {&a.q, &a.k, &a.v, &a.out, &a.grad_out, &a.dq, &a.dk, &a.dv}) {
    if (t->stride(0) > limit / 128)
      return Support::No("attention backward pitch exceeds kernel indexing");
    auto remaining = limit;
    for (int axis = 0; axis < 3; ++axis) {
      const auto steps = t->size(axis) - 1;
      if (steps && t->stride(axis) > remaining / steps)
        return Support::No("attention backward span exceeds kernel indexing");
      remaining -= steps * t->stride(axis);
    }
  }
  if (a.q.size(1) != a.k.size(1) &&
      (!a.dk.IsContiguous() || !a.dv.IsContiguous() ||
       a.k.size(0) > limit / a.q.size(1) / a.q.size(2)))
    return Support::No("invalid grouped gradient output shape or strides");
  // The pinned device code uses int32 intermediates for padded row offsets.
  if ((a.q.size(0) + 128 * batch) > limit / a.q.size(1) / head_dim_bin(a.q.size(2)))
    return Support::No("packed backward exceeds padded workspace indexing");
  return Support::Yes();
}
}  // namespace

class VarlenBackward final : public sdk::Implementation<Backward> {
  BwdParams params_{};
  std::size_t bytes_, delta_, accum_, grouped_k_ = 0, grouped_v_ = 0;

 public:
  VarlenBackward(const Backward::Args &a, const Backward::Attrs &at) {
    VarlenSubmission fwd;
    fwd.prepare(a.q, a.k, a.v, a.cu_seqlens_q, std::nullopt, at.max_seqlen_q,
                at.max_seqlen_k, at.softmax_scale, at.causal, at.window_size, a.out);
    static_cast<infini_ops_flash::Flash_fwd_params &>(params_) = fwd.impl_->params;
    const auto rows = a.q.size(0) + 128 * (a.cu_seqlens_q.size(0) - 1);
    const auto heads = a.q.size(1);
    WorkspaceLayout layout;
    delta_ = layout.append(checked_product({rows, heads, sizeof(float)}));
    accum_ = layout.append(checked_product({rows, heads, std::size_t(params_.d_rounded), sizeof(float)}));
    if (a.q.size(1) != a.k.size(1)) {
      const auto bytes = checked_product({a.k.size(0), heads, a.q.size(2), sizeof(std::uint16_t)});
      grouped_k_ = layout.append(bytes);
      grouped_v_ = layout.append(bytes);
    }
    bytes_ = layout.required();
  }
  bool capture_safe() const override { return false; }
  std::size_t workspace_size_in_bytes() const override { return bytes_; }

  void execute(const Context &ctx, const Backward::Args &a, const Backward::Attrs &) override {
    if (!ctx.workspace || ctx.workspace_size_in_bytes < bytes_ ||
        reinterpret_cast<std::uintptr_t>(ctx.workspace) % kWorkspaceAlignment)
      throw std::invalid_argument("packed backward requires aligned external workspace");
    check_workspace(ctx.workspace, bytes_, {&a.q, &a.k, &a.v, &a.cu_seqlens_q, &a.cu_seqlens_k,
                                            &a.out, &a.softmax_lse, &a.grad_out, &a.dq, &a.dk, &a.dv});
    DeviceScope guard(ctx.device.index());
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    if (!nvidia::PlanMetadata::accepts(stream))
      throw std::invalid_argument("packed backward stream context mismatch");
    auto p = params_;
    auto addr = [](const Tensor &t) { return const_cast<void *>(t.data()); };
    p.q_ptr = addr(a.q);
    p.k_ptr = addr(a.k);
    p.v_ptr = addr(a.v);
    p.o_ptr = addr(a.out);
    p.cu_seqlens_q = static_cast<int *>(addr(a.cu_seqlens_q));
    p.cu_seqlens_k = static_cast<int *>(addr(a.cu_seqlens_k));
    p.softmax_lse_ptr = addr(a.softmax_lse);
    p.do_ptr = addr(a.grad_out);
    p.dq_ptr = addr(a.dq);
    p.dk_ptr = addr(a.dk);
    p.dv_ptr = addr(a.dv);
    p.do_row_stride = a.grad_out.stride(0);
    p.do_head_stride = a.grad_out.stride(1);
    p.dq_row_stride = a.dq.stride(0);
    p.dq_head_stride = a.dq.stride(1);
    p.dk_row_stride = a.dk.stride(0);
    p.dk_head_stride = a.dk.stride(1);
    p.dv_row_stride = a.dv.stride(0);
    p.dv_head_stride = a.dv.stride(1);
    auto *base = static_cast<std::byte *>(ctx.workspace);
    p.dsoftmax_sum = base + delta_;
    p.dq_accum_ptr = base + accum_;
    if (p.h_h_k_ratio > 1) {
      p.dk_ptr = base + grouped_k_;
      p.dv_ptr = base + grouped_v_;
      p.dk_head_stride = p.dv_head_stride = p.d;
      p.dk_row_stride = p.dv_row_stride = p.d * p.h;
    }
    launch_backward(p, stream);
    if (p.h_h_k_ratio > 1)
      merge_grouped_gradients(p, addr(a.dk), addr(a.dv), static_cast<int>(a.k.size(0)), stream);
  }
};

void register_varlen_backward(sdk::Registry &registry) {
  registry.add<Backward>({"nvidia.flashattention.flash_attn_varlen_backward", Backward::hash,
      qualify_backward,
      [](const Context &, const Backward::Args &a, const Backward::Attrs &attrs) {
        return std::make_unique<VarlenBackward>(a, attrs);
      }, Device::Type::kNvidia});
}
#endif

} // namespace infini::ops::nvidia_flashattention
