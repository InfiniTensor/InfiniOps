#include "submission.h"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "flash_common.h"
#include "flash_head_dim.h"
#include "flash_limits.h"
#include "flash_workspace.h"
#include "infini_flash_cuda.h"
#include "num_splits.h"

namespace infini::ops::nvidia_flashattention {
namespace {
using nvidia_flashattention::DeviceScope;
using nvidia_flashattention::plain_layout;
using nvidia_flashattention::vector_aligned;

std::size_t product(std::initializer_list<std::size_t> sizes) {
  std::size_t result = 1;
  for (auto size : sizes) {
    if (size && result > std::numeric_limits<std::size_t>::max() / size)
      throw std::overflow_error("native Attention scratch size overflow");
    result *= size;
  }
  return result;
}

}  // namespace

struct KvSubmission::Impl {
  infini_ops_flash::Flash_fwd_params params{};
  std::size_t workspace_bytes = 0;
  std::size_t lse_offset = 0, lse_accum_offset = 0, out_accum_offset = 0;
  std::optional<double> scale;
  int64_t requested_splits;
  bool requested_causal;
  std::array<int64_t, 2> requested_window;
  bool lengths_present;
};

bool KvSubmission::supports_layout(const Tensor &q, const Tensor &k, const Tensor &v,
    const std::optional<Tensor> &lengths, const std::optional<Tensor> &blocks, const Tensor &out) {
  if (!plain_layout(q, 4) || !plain_layout(k, 4) || !plain_layout(v, 4) ||
      !plain_layout(out, 4) || !nvidia_flashattention::head_dim_bin(q.size(3)) ||
      q.device().type() != Device::Type::kNvidia)
    return false;
#ifdef INFINIOPS_NVIDIA_FLASH_RESTRICTED
  if (!built_variant(head_dim_bin(q.size(3)), q.dtype())) return false;
#endif
  // Upstream vectorized loads/stores require 16-byte-aligned rows and heads.
  // Metadata-only descriptor views may have null data until invocation.
  for (auto tensor : {q, k, v, out})
    if (!vector_aligned(tensor)) return false;
  if ((lengths && !plain_layout(*lengths, 1)) ||
      (blocks &&
       (!plain_layout(*blocks, 2) ||
        blocks->size(1) > kMaxLength / k.size(1))))
    return false;
  return supports_device(q.device());
}

void KvSubmission::prepare(const Tensor &q, const Tensor &cache, const Tensor &value_cache,
    const std::optional<Tensor> &lengths, const std::optional<Tensor> &blocks,
    std::optional<double> scale, bool causal, const std::vector<std::int64_t> &window_size,
    std::int64_t splits, const Tensor &out, std::int64_t logical_bound) {
  const auto device_index = q.device().index();
  DeviceScope device(device_index);
  int major, sms;
  INFINI_FLASH_CUDA_CHECK(cudaDeviceGetAttribute(
      &major, cudaDevAttrComputeCapabilityMajor, device_index));
  INFINI_FLASH_CUDA_CHECK(cudaDeviceGetAttribute(
      &sms, cudaDevAttrMultiProcessorCount, device_index));
  if (major < 8)
    throw std::invalid_argument("native Attention requires SM80 or newer");
  auto state = std::make_shared<Impl>();
  state->scale = scale;
  state->requested_splits = splits;
  state->requested_causal = causal;
  state->requested_window = {window_size[0], window_size[1]};
  state->lengths_present = lengths.has_value();
  auto& p = state->params;
  p.b = q.size(0);
  p.h = q.size(2);
  p.h_k = cache.size(2);
  p.d = q.size(3);
  p.d_rounded = nvidia_flashattention::head_dim_bin(p.d);
  p.seqlen_q = q.size(1);
  p.seqlen_k = logical_bound > 0
                   ? logical_bound
                   : (blocks ? blocks->size(1) * cache.size(1) : cache.size(1));
  p.q_batch_stride = q.stride(0);
  p.q_row_stride = q.stride(1);
  p.q_head_stride = q.stride(2);
  p.o_batch_stride = out.stride(0);
  p.o_row_stride = out.stride(1);
  p.o_head_stride = out.stride(2);
  // Preserve upstream's no-copy decode GQA transpose, including strided Q.
  // It reinterprets heads as query positions and is valid only globally.
  const bool finite_window = window_size[0] >= 0;
  if (!finite_window && p.seqlen_q == 1 && p.h > p.h_k) {
    const int groups = p.h / p.h_k;
    p.seqlen_q = groups;
    p.h = p.h_k;
    p.q_row_stride = q.stride(2);
    p.q_head_stride = q.stride(2) * groups;
    p.o_row_stride = out.stride(2);
    p.o_head_stride = out.stride(2) * groups;
  }
  p.h_h_k_ratio = p.h / p.h_k;
  p.k_batch_stride = cache.stride(0);
  p.k_row_stride = cache.stride(1);
  p.k_head_stride = cache.stride(2);
  p.v_batch_stride = value_cache.stride(0);
  p.v_row_stride = value_cache.stride(1);
  p.v_head_stride = value_cache.stride(2);
  p.seqlen_q_rounded = rounded_length(p.seqlen_q);
  p.seqlen_k_rounded = rounded_length(p.seqlen_k);
  // Finite right-zero masking is causal via the local kernel, not the global
  // causal specialization. Keep the real single-token query geometry.
  p.is_causal = !finite_window && causal && q.size(1) != 1;
  p.window_size_left = finite_window ? static_cast<int>(window_size[0])
                                     : (p.is_causal ? p.seqlen_k : -1);
  p.window_size_right = finite_window ? 0 : (p.is_causal ? 0 : -1);
  p.is_bf16 = q.dtype() == DataType::kBFloat16;
  p.scale_softmax = scale.value_or(1.0 / std::sqrt(static_cast<double>(p.d)));
  if (!std::isfinite(p.scale_softmax))
    throw std::invalid_argument("nonfinite Attention scale");
  // Preserve upstream's double-precision M_LOG2E multiplication before the
  // final float assignment rather than introducing another rounded constant.
  p.scale_softmax_log2 = p.scale_softmax * M_LOG2E;
  p.p_dropout = p.rp_dropout = 1.f;
  p.p_dropout_in_uint8_t = 255;
  p.scale_softmax_rp_dropout = p.scale_softmax;
  p.is_seqlens_k_cumulative = !lengths;
  p.page_block_size = blocks ? cache.size(1) : 1;
  p.block_table_batch_stride = blocks ? blocks->stride(0) : 0;
  const auto work_blocks =
      product({static_cast<std::size_t>(p.b), static_cast<std::size_t>(p.h),
               static_cast<std::size_t>((p.seqlen_q + 63) / 64)});
  if (work_blocks > std::numeric_limits<int>::max())
    throw std::overflow_error("native Attention scheduling size overflow");
  const int block_n = nvidia_flashattention::split_block_n(p.d_rounded);
  p.num_splits = splits > 0 ? splits
                            : infini_ops_flash::num_splits_heuristic(
                                  static_cast<int>(work_blocks), sms * 2,
                                  (p.seqlen_k + block_n - 1) / block_n, 128);
  auto bytes =
      product({static_cast<std::size_t>(p.b), static_cast<std::size_t>(p.h),
               static_cast<std::size_t>(p.seqlen_q), sizeof(float)});
  nvidia_flashattention::WorkspaceLayout layout;
  state->lse_offset = layout.append(bytes);
  if (p.num_splits > 1) {
    const auto split_bytes =
        product({bytes, static_cast<std::size_t>(p.num_splits)});
    state->lse_accum_offset = layout.append(split_bytes);
    state->out_accum_offset = layout.append(
        product({split_bytes, static_cast<std::size_t>(p.d_rounded)}));
  }
  state->workspace_bytes = layout.required();
  impl_ = std::move(state);
}

std::size_t KvSubmission::workspace_size_in_bytes() const {
  return impl_->workspace_bytes;
}

bool KvSubmission::matches_configuration(bool has_lengths, std::optional<double> scale,
    bool causal, const std::vector<std::int64_t> &window, std::int64_t splits) const {
  return impl_->lengths_present == has_lengths && impl_->scale == scale &&
         impl_->requested_causal == causal && window.size() == 2 &&
         window[0] == impl_->requested_window[0] && window[1] == impl_->requested_window[1] &&
         splits == impl_->requested_splits;
}

void KvSubmission::run(cudaStream_t stream, void *workspace, std::size_t available, const Tensor &q,
    const Tensor &k, const Tensor &v, const std::optional<Tensor> &lengths,
    const std::optional<Tensor> &blocks, const Tensor &out) const {
  const auto device_index = q.device().index();
  DeviceScope device(device_index);
  nvidia_flashattention::WorkspaceLease scratch(workspace, available,
                                       impl_->workspace_bytes, stream,
                                       device_index);
  auto p = impl_->params;  // Dynamic addresses, never cached input values.
  auto* scratch_bytes = static_cast<std::byte*>(scratch.data());
  p.softmax_lse_ptr = scratch_bytes + impl_->lse_offset;
  if (p.num_splits > 1) {
    p.softmax_lseaccum_ptr = scratch_bytes + impl_->lse_accum_offset;
    p.oaccum_ptr = scratch_bytes + impl_->out_accum_offset;
  }
  // Upstream parameter struct uses void* even for the read-only query.
  p.q_ptr = const_cast<void*>(q.data());
  p.k_ptr = const_cast<void *>(k.data());
  p.v_ptr = const_cast<void *>(v.data());
  p.o_ptr = const_cast<void *>(out.data());
  p.cu_seqlens_k = lengths ? const_cast<int *>(static_cast<const int *>(lengths->data())) : nullptr;
  p.block_table = blocks ? const_cast<int *>(static_cast<const int *>(blocks->data())) : nullptr;
  nvidia_flashattention::launch_splitkv(p, stream);
  scratch.finish();
}
} // namespace infini::ops::nvidia_flashattention
