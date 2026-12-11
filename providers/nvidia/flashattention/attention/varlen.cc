#include "submission.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "flash_common.h"
#include "flash_head_dim.h"
#include "flash_workspace.h"
#include "infini_flash_cuda.h"

namespace infini::ops::nvidia_flashattention {
namespace {

using nvidia_flashattention::DeviceScope;
using nvidia_flashattention::plain_layout;
using nvidia_flashattention::vector_aligned;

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
  const bool valid_window = window_size.size() == 2 &&
      ((window_size[0] == -1 && window_size[1] == -1) ||
       (window_size[0] >= 0 &&
        window_size[0] <= std::numeric_limits<int>::max() - 127 &&
        window_size[1] == 0));
  if (!plain_layout(q, 3) || !plain_layout(out, 3) ||
      !plain_layout(k, paged ? 4 : 3) || !plain_layout(v, paged ? 4 : 3) ||
      !nvidia_flashattention::head_dim_bin(q.size(2)) ||
      q.device().type() != Device::Type::kNvidia || !vector_aligned(q) ||
      !vector_aligned(k) || !vector_aligned(v) || !vector_aligned(out) ||
      !plain_layout(cu_seqlens_q, 1) || !plain_layout(cu_seqlens_k, 1) ||
      !int_aligned(cu_seqlens_q) || !int_aligned(cu_seqlens_k) ||
      max_seqlen_q > std::numeric_limits<int>::max() - 127 ||
      max_seqlen_k > std::numeric_limits<int>::max() - 127 ||
      max_seqlen_q > q.size(0) ||
      !valid_window)
    return false;
  if (paged) {
    if (!plain_layout(*block_table, 2) || !int_aligned(*block_table) ||
        block_table->size(1) >
            (std::numeric_limits<int>::max() - 127) / k.size(1) ||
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
  p.seqlen_q_rounded = ((p.seqlen_q + 127) / 128) * 128;
  p.seqlen_k_rounded = ((p.seqlen_k + 127) / 128) * 128;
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
    const Tensor &cu_seqlens_k, const std::optional<Tensor> &block_table, const Tensor &out) const {
  const auto device_index = q.device().index();
  DeviceScope device(device_index);
  nvidia_flashattention::WorkspaceLease scratch(workspace, available,
                                       impl_->workspace_bytes, stream,
                                       device_index);
  auto p = impl_->params;
  p.softmax_lse_ptr =
      static_cast<std::byte*>(scratch.data()) + impl_->lse_offset;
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
  scratch.finish();
}

} // namespace infini::ops::nvidia_flashattention
