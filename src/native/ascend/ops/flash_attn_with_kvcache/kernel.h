#ifndef INFINI_OPS_ASCEND_FLASH_ATTN_WITH_KVCACHE_KERNEL_H_
#define INFINI_OPS_ASCEND_FLASH_ATTN_WITH_KVCACHE_KERNEL_H_

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_incre_flash_attention_v4.h"
#include "aclnnop/aclnn_prompt_flash_attention_v3.h"
#include <limits>
#include "base/flash_attn_with_kvcache.h"
#include "capture_handle.h"
#include "native/ascend/common.h"
#include "native/ascend/runtime_.h"
#include "native/ascend/qwen4_aclnn_utils_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

#ifdef INFINIOPS_ASCEND_CUSTOM_PAGED_ATTENTION
#include "aclrtlaunch_infinilm_paged_attention_bf16_i32.h"
#include "aclrtlaunch_infinilm_paged_attention_f16_i32.h"
#include "aclrtlaunch_infinilm_paged_attention_fai_bf16_i32.h"
#endif

namespace infini::ops {
namespace {
struct InfinilmFaiTiling {
  uint64_t mm1OutSize = 0;
  uint64_t smOnlineOutSize = 0;
  uint64_t mm2OutSize = 0;
  uint32_t batch = 0;
  uint32_t numHeads = 0;
  uint32_t kvHeads = 0;
  uint32_t embeddingSize = 0;
  uint32_t embeddingSizeV = 0;
  uint32_t blockSize = 0;
  uint32_t maxNumBlocksPerBatch = 0;
  uint32_t firstBatchTaskNum = 0;
  uint32_t totalTaskNum = 0;
  uint32_t mainLoopTaskNum = 0;
  uint32_t tailLoopTaskNum = 0;
  uint32_t tailStartBatch = 0;
  uint32_t tailStartN2 = 0;
  uint32_t tailKvNBlockTile = 0;
  uint32_t maskType = 0;
  float scaleValue = 0.0F;
  uint32_t sparseMode = 0;
  int64_t preToken = 0;
  int64_t nextToken = 0;
  uint64_t qStride = 0;
  uint64_t oStride = 0;
};
}  // namespace

template <>
class Operator<FlashAttnWithKvcache, Device::Type::kAscend>
    : public FlashAttnWithKvcache, public CapturePreparation {
 public:
  Operator(const Tensor q, Tensor k_cache, Tensor v_cache, Tensor out)
      : Operator(q, k_cache, v_cache, std::nullopt, std::nullopt, std::nullopt,
                 std::nullopt, std::optional<Tensor>{}, std::nullopt,
                 std::nullopt, std::nullopt, std::nullopt, std::nullopt, false,
                 {-1, -1}, 0.0, true, 0, false, out, std::nullopt) {}

  Operator(const Tensor q, Tensor k_cache, Tensor v_cache,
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
           std::optional<Tensor> softmax_lse)
      : FlashAttnWithKvcache(q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
                             cache_seqlens, cache_batch_idx, cache_leftpad,
                             block_table, alibi_slopes, softmax_scale, causal,
                             window_size, softcap, rotary_interleaved,
                             num_splits, return_softmax_lse, out, softmax_lse) {
    is_causal_ = causal;
    Initialize(q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
               cache_batch_idx, cache_leftpad, block_table, alibi_slopes,
               window_size, softcap, num_splits, return_softmax_lse, out,
               softmax_lse);
  }

  Operator(const Tensor q, Tensor k_cache, Tensor v_cache,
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
           std::optional<Tensor> softmax_lse)
      : FlashAttnWithKvcache(q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
                             cache_seqlens, cache_batch_idx, cache_leftpad,
                             block_table, alibi_slopes, softmax_scale, causal,
                             window_size, softcap, rotary_interleaved,
                             num_splits, return_softmax_lse, out, softmax_lse) {
    is_causal_ = causal;
    Initialize(q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
               cache_batch_idx, cache_leftpad, block_table, alibi_slopes,
               window_size, softcap, num_splits, return_softmax_lse, out,
               softmax_lse);
#ifdef INFINIOPS_ASCEND_CUSTOM_PAGED_ATTENTION
    const auto custom_q = paged_ ? SqueezeSequenceView(q) : q;
    const auto custom_out = paged_ ? SqueezeSequenceView(out) : out;
    if (fai_tiling_ && CanRunFai(custom_q, k_cache, v_cache, cache_seqlens,
                                 std::nullopt, block_table, custom_out)) {
      kernel_ = Kernel::kFai;
    } else if (CanRunPagedCustom(custom_q, k_cache, v_cache, cache_seqlens,
                                 std::nullopt, block_table, custom_out)) {
      kernel_ = Kernel::kPaged;
    }
#endif
    if (kernel_ == Kernel::kVendor && cache_seqlens) {
      vendor_lengths_.emplace(*cache_seqlens);
    }
  }

  using FlashAttnWithKvcache::operator();

  bool capture_safe() const override { return !vendor_lengths_; }

  bool PrepareCapture(const HostInputLookup& lookup) override {
    if (capture_safe()) return true;
    if (!lookup || !AscendRuntime::SupportsGraphTaskUpdate()) return false;
    host_lengths_ =
        std::static_pointer_cast<const int32_t>(lookup(*vendor_lengths_));
    return static_cast<bool>(host_lengths_);
  }

  ~Operator() override {
    if (fai_tiling_ != nullptr && ascend::IsAclRuntimeAlive()) {
      (void)aclrtFree(fai_tiling_);
      fai_tiling_ = nullptr;
    }
  }

  void operator()(const Tensor q, Tensor k_cache, Tensor v_cache,
                  const std::optional<Tensor> k, const std::optional<Tensor> v,
                  const std::optional<Tensor> rotary_cos,
                  const std::optional<Tensor> rotary_sin,
                  const int64_t cache_seqlens,
                  const std::optional<Tensor> cache_batch_idx,
                  const std::optional<Tensor> cache_leftpad,
                  const std::optional<Tensor> block_table,
                  const std::optional<Tensor> alibi_slopes,
                  const std::optional<double> softmax_scale, const bool causal,
                  const std::vector<int64_t> window_size, const double softcap,
                  const bool rotary_interleaved, const int64_t num_splits,
                  const bool return_softmax_lse, Tensor out,
                  std::optional<Tensor> softmax_lse) const override {
    ValidateRuntimeArguments(k, v, rotary_cos, rotary_sin, cache_batch_idx,
                             cache_leftpad, alibi_slopes, window_size, softcap,
                             num_splits, return_softmax_lse, softmax_lse);
    Run(q, k_cache, v_cache, std::nullopt, cache_seqlens, block_table,
        softmax_scale, causal, out);
    (void)rotary_interleaved;
  }

  void operator()(const Tensor q, Tensor k_cache, Tensor v_cache,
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
                  std::optional<Tensor> softmax_lse) const override {
    ValidateRuntimeArguments(k, v, rotary_cos, rotary_sin, cache_batch_idx,
                             cache_leftpad, alibi_slopes, window_size, softcap,
                             num_splits, return_softmax_lse, softmax_lse);
    Run(q, k_cache, v_cache, cache_seqlens, std::nullopt, block_table,
        softmax_scale, causal, out);
    (void)rotary_interleaved;
  }

 private:
  using AscendRuntime = rt::runtime::Runtime<Device::Type::kAscend>;
  static Tensor BnsdView(const Tensor tensor) {
    auto shape = Tensor::Shape{tensor.shape()};
    auto strides = Tensor::Strides{tensor.strides()};
    std::swap(shape[1], shape[2]);
    std::swap(strides[1], strides[2]);
    return Tensor{const_cast<void*>(tensor.data()), shape, tensor.dtype(),
                  tensor.device(), strides};
  }

  static Tensor SqueezeSequenceView(const Tensor tensor) {
    auto shape = Tensor::Shape{tensor.shape()};
    auto strides = Tensor::Strides{tensor.strides()};
    Tensor::Shape squeezed_shape{shape[0], shape[2], shape[3]};
    Tensor::Strides squeezed_strides{strides[0], strides[2], strides[3]};
    return Tensor{const_cast<void*>(tensor.data()), squeezed_shape,
                  tensor.dtype(), tensor.device(), squeezed_strides};
  }

  void Initialize(const Tensor q, const Tensor k_cache, const Tensor v_cache,
                  const std::optional<Tensor>& k,
                  const std::optional<Tensor>& v,
                  const std::optional<Tensor>& rotary_cos,
                  const std::optional<Tensor>& rotary_sin,
                  const std::optional<Tensor>& cache_batch_idx,
                  const std::optional<Tensor>& cache_leftpad,
                  const std::optional<Tensor>& block_table,
                  const std::optional<Tensor>& alibi_slopes,
                  const std::vector<int64_t>& window_size, double softcap,
                  int64_t num_splits, bool return_softmax_lse, const Tensor out,
                  const std::optional<Tensor>& softmax_lse) {
    assert((!block_table.has_value() || q.size(1) == 1) &&
           "Ascend `FlashAttnWithKvcache` paged mode supports single-token decode");
    assert((!block_table || (q.IsContiguous() && k_cache.IsContiguous() &&
           v_cache.IsContiguous())) && out.IsContiguous() &&
           "Ascend `FlashAttnWithKvcache` requires contiguous tensors");
    assert(!k.has_value() && !v.has_value() && !rotary_cos.has_value() &&
           !rotary_sin.has_value() && !cache_batch_idx.has_value() &&
           !cache_leftpad.has_value() && !alibi_slopes.has_value() &&
           "Ascend `FlashAttnWithKvcache` does not support optional cache "
           "updates, rotary inputs, cache remapping, left padding, or ALiBi");
    assert(window_size == std::vector<int64_t>({-1, -1}) && softcap == 0.0 &&
           num_splits == 0 && !return_softmax_lse && !softmax_lse.has_value() &&
           "Ascend `FlashAttnWithKvcache` does not support windowing, "
           "softcap, split execution, or softmax LSE output");

    paged_ = block_table.has_value();
    auto q_view = paged_ ? BnsdView(q) : q;
    auto out_view = paged_ ? BnsdView(out) : out;
    query_cache_ = ascend::AclTensorCache(
        paged_ ? q_view : Tensor{const_cast<void*>(q.data()), q.shape(),
                                 q.dtype(), q.device()});
    out_cache_ = ascend::AclTensorCache(out_view);
    if (paged_) block_table_cache_ = ascend::AclTensorCache(*block_table);
    seq_i32_host_.resize(batch_size_);
    seq_i64_host_.resize(batch_size_);
#ifdef INFINIOPS_ASCEND_CUSTOM_PAGED_ATTENTION
    if (paged_ && q.dtype() == DataType::kBFloat16 &&
        k_cache.size(2) > 0 && (q.size(2) % k_cache.size(2) == 0) &&
        (q.size(2) / k_cache.size(2) <= 128) && q.size(3) == k_cache.size(3) &&
        block_table->IsContiguous() && k_cache.IsContiguous() &&
        v_cache.IsContiguous()) {
      ascend::CheckAcl(aclrtMalloc(&fai_tiling_, sizeof(InfinilmFaiTiling),
                                   ACL_MEM_MALLOC_HUGE_FIRST),
                       "FAI paged attention tiling allocation");
    }
#endif
  }

  void Run(const Tensor q, const Tensor k_cache, const Tensor v_cache,
           const std::optional<Tensor> cache_seqlens,
           const std::optional<int64_t> scalar_cache_seqlens,
           const std::optional<Tensor> block_table,
           const std::optional<double> softmax_scale, const bool causal,
           Tensor out) const {
    auto stream = static_cast<aclrtStream>(stream_);
    assert(block_table.has_value() == paged_ &&
           "Ascend `FlashAttnWithKvcache` cache mode changed between calls");
#ifdef INFINIOPS_ASCEND_CUSTOM_PAGED_ATTENTION
    const Tensor custom_q =
        paged_ && q.ndim() == 4 && q.size(1) == 1 ? SqueezeSequenceView(q) : q;
    const Tensor custom_out = paged_ && out.ndim() == 4 && out.size(1) == 1
                                  ? SqueezeSequenceView(out)
                                  : out;
    if (kernel_ == Kernel::kFai) {
      RunFai(custom_q, k_cache, v_cache, *cache_seqlens, *block_table,
             softmax_scale, custom_out, stream);
      return;
    }
    if (kernel_ == Kernel::kPaged) {
      RunPagedCustom(custom_q, k_cache, v_cache, *cache_seqlens, *block_table,
                     softmax_scale, custom_out, stream);
      return;
    }
#endif
    const auto* capture = dynamic_cast<const CaptureHandle*>(handle_ptr_.get());
    const int32_t* lengths = nullptr;
    if (capture && vendor_lengths_) {
      if (!host_lengths_ || !cache_seqlens ||
          vendor_lengths_->data() != cache_seqlens->data()) {
        throw std::logic_error("unbound Ascend attention capture input");
      }
      lengths = host_lengths_.get();
    }
    RunVendor(q, k_cache, v_cache, cache_seqlens, scalar_cache_seqlens,
              block_table, softmax_scale, causal, out, lengths, capture,
              nullptr);
  }

  void RunVendor(const Tensor q, const Tensor k_cache, const Tensor v_cache,
                 const std::optional<Tensor> cache_seqlens,
                 const std::optional<int64_t> scalar_cache_seqlens,
                 const std::optional<Tensor> block_table,
                 const std::optional<double> softmax_scale, const bool causal,
                 Tensor out, const int32_t* lengths,
                 const CaptureHandle* capture,
                 AscendRuntime::GraphTaskGroup group) const {
    const bool recording_group = capture && lengths;
    auto stream = static_cast<aclrtStream>(stream_);
    if (lengths) std::copy_n(lengths, batch_size_, seq_i64_host_.begin());
    auto actual_seq_lengths =
        lengths ? aclCreateIntArray(seq_i64_host_.data(), seq_i64_host_.size())
                : MakeSeqLengths(cache_seqlens, scalar_cache_seqlens, stream);
    assert(!paged_ || actual_seq_lengths != nullptr &&
                          "Ascend paged attention requires sequence lengths");

    auto max_cache_length = static_cast<int64_t>(
        paged_ ? block_table->size(1) * k_cache.size(1) : k_cache.size(1));
    assert(std::all_of(seq_i64_host_.begin(), seq_i64_host_.end(),
                       [&](int64_t length) {
                         return length >= 0 && length <= max_cache_length;
                       }) &&
           "Ascend `FlashAttnWithKvcache` received invalid sequence lengths");

    // The vision encoder can supply views into a packed QKV projection.
    // Stage only non-dense inputs, keeping all three live through the launch.
    auto dense = [&](const Tensor& x, const char* name) -> Tensor {
      if (paged_) return BnsdView(x);
      if (x.IsContiguous()) return x;
      auto& buf = ascend::GetWorkspacePool().Ensure(
          stream, x.numel() * x.element_size(), name);
      Tensor tmp{buf.buf, x.shape(), x.dtype(), x.device()};
      ascend::qwen4::AclTensorGuard src(ascend::BuildAclTensor(x));
      ascend::qwen4::AclTensorGuard dst(ascend::BuildAclTensor(tmp));
      ascend::qwen4::RunCopy(dst, src, stream);
      return tmp;
    };
    auto query_view = dense(q, "flash_q");
    auto key_view = dense(k_cache, "flash_k");
    auto value_view = dense(v_cache, "flash_v");
    auto out_view = paged_ ? BnsdView(out) : out;
    auto t_query = query_cache_.get(const_cast<void*>(query_view.data()));
    auto t_key = ascend::BuildAclTensor(key_view);
    auto t_value = ascend::BuildAclTensor(value_view);
    auto t_out = out_cache_.get(out_view.data());
    aclTensor* t_block_table = nullptr;
    if (block_table.has_value()) {
      t_block_table =
          block_table_cache_.get(const_cast<void*>(block_table->data()));
    }

    const aclTensor* key_tensors[] = {t_key};
    const aclTensor* value_tensors[] = {t_value};
    auto key_list = aclCreateTensorList(key_tensors, 1);
    auto value_list = aclCreateTensorList(value_tensors, 1);
    assert(key_list && value_list &&
           "Ascend `FlashAttnWithKvcache` failed to create tensor lists");

    auto scale = softmax_scale.value_or(
        1.0 / std::sqrt(static_cast<double>(head_size_)));
    auto num_heads = static_cast<int64_t>(q.size(2));
    auto num_kv_heads = static_cast<int64_t>(k_cache.size(2));
    auto block_size = paged_ ? static_cast<int64_t>(k_cache.size(1)) : 0;
    auto* layout = paged_ ? bnsd_layout_.data() : bsnd_layout_.data();

    if (!paged_ && q.size(1) > 1) {
      aclOpExecutor* executor = nullptr;
      uint64_t workspace_size = 0;
      const int64_t pre_tokens = std::numeric_limits<int32_t>::max();
      const int64_t next_tokens =
          causal ? 0 : std::numeric_limits<int32_t>::max();
      const int64_t sparse_mode = causal ? 3 : 0;
      auto ret = aclnnPromptFlashAttentionV3GetWorkspaceSize(
          t_query, t_key, t_value, nullptr, nullptr, actual_seq_lengths,
          actual_seq_lengths, nullptr, nullptr, nullptr, nullptr, nullptr,
          num_heads, scale, pre_tokens, next_tokens, bsnd_layout_.data(),
          num_kv_heads, sparse_mode, 0, t_out, &workspace_size, &executor);
      auto destroy_prompt = [&] {
        aclDestroyTensorList(key_list);
        aclDestroyTensorList(value_list);
        if (actual_seq_lengths) aclDestroyIntArray(actual_seq_lengths);
      };
      if (ret != ACL_SUCCESS) {
        destroy_prompt();
        throw std::runtime_error(
            "Ascend prompt attention workspace query failed: " +
            std::to_string(ret));
      }
      auto& arena = ascend::GetWorkspacePool().Ensure(stream, workspace_size);
      ret = aclnnPromptFlashAttentionV3(arena.buf, workspace_size, executor,
                                        stream);
      destroy_prompt();
      if (ret != ACL_SUCCESS) {
        throw std::runtime_error("Ascend prompt attention task failed: " +
                                 std::to_string(ret));
      }
      return;
    }
    aclOpExecutor* executor = nullptr;
    uint64_t workspace_size = 0;
    auto ret = aclnnIncreFlashAttentionV4GetWorkspaceSize(
        t_query, key_list, value_list, nullptr, nullptr, actual_seq_lengths,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        t_block_table, nullptr, num_heads, scale, layout, num_kv_heads,
        block_size, 0, t_out, &workspace_size, &executor);
    auto destroy_args = [&] {
      aclDestroyTensorList(key_list);
      aclDestroyTensorList(value_list);
      if (actual_seq_lengths) aclDestroyIntArray(actual_seq_lengths);
    };
    if (ret != ACL_SUCCESS) {
      destroy_args();
      throw std::runtime_error("Ascend attention workspace query failed: " +
                               std::to_string(ret));
    }

    auto& arena = ascend::GetWorkspacePool().Ensure(stream, workspace_size);
    aclError status = ACL_SUCCESS;
    if (group) status = AscendRuntime::GraphTaskUpdateBegin(stream, group);
    if (recording_group) status = AscendRuntime::GraphTaskGroupBegin(stream);
    if (status == ACL_SUCCESS) {
      ret = aclnnIncreFlashAttentionV4(arena.buf, workspace_size, executor,
                                       stream);
      if (group) status = AscendRuntime::GraphTaskUpdateEnd(stream);
      if (recording_group)
        status = AscendRuntime::GraphTaskGroupEnd(stream, &group);
    }
    destroy_args();
    if (status != ACL_SUCCESS || ret != ACL_SUCCESS) {
      throw std::runtime_error(
          "Ascend attention task failed: " +
          std::to_string(status != ACL_SUCCESS ? status : ret));
    }
    if (recording_group) {
      if (!group)
        throw std::runtime_error("missing Ascend attention task group");
      capture->BeforeReplay([=] {
        RunVendor(q, k_cache, v_cache, cache_seqlens, scalar_cache_seqlens,
                  block_table, softmax_scale, causal, out, lengths, nullptr,
                  group);
      });
    }
  }

#ifdef INFINIOPS_ASCEND_CUSTOM_PAGED_ATTENTION
  bool CanRunFai(const Tensor q, const Tensor k_cache, const Tensor v_cache,
                 const std::optional<Tensor>& cache_seqlens,
                 const std::optional<int64_t>& scalar_cache_seqlens,
                 const std::optional<Tensor>& block_table,
                 const Tensor out) const {
    // The FAI decode kernel faults on large variable-length batches.
    // Use the strided paged kernel outside the validated small-batch range.
    if (q.size(0) > 4) return false;
    return !scalar_cache_seqlens.has_value() && cache_seqlens.has_value() &&
           block_table.has_value() && q.dtype() == DataType::kBFloat16 &&
           k_cache.size(2) > 0 && (q.size(1) % k_cache.size(2) == 0) &&
           (q.size(1) / k_cache.size(2) <= 128) &&
           cache_seqlens->dtype() == DataType::kInt32 &&
           cache_seqlens->IsContiguous() && block_table->IsContiguous() &&
           q.stride(1) == q.size(2) && q.stride(2) == 1 &&
           out.stride(1) == out.size(2) && out.stride(2) == 1 &&
           k_cache.IsContiguous() && v_cache.IsContiguous() &&
           q.dtype() == k_cache.dtype() && q.dtype() == v_cache.dtype();
  }

  void RunFai(const Tensor q, const Tensor k_cache, const Tensor v_cache,
              const Tensor cache_seqlens, const Tensor block_table,
              const std::optional<double> softmax_scale, Tensor out,
              aclrtStream stream) const {
    constexpr uint64_t kSegmentBytes = uint64_t{64} << 20;
    constexpr uint32_t kAtlasA2BlockCount = 20;
    InfinilmFaiTiling tiling{};
    tiling.mm1OutSize = kSegmentBytes;
    tiling.smOnlineOutSize = kSegmentBytes;
    tiling.mm2OutSize = kSegmentBytes;
    tiling.batch = static_cast<uint32_t>(q.size(0));
    tiling.numHeads = static_cast<uint32_t>(q.size(1));
    tiling.kvHeads = static_cast<uint32_t>(k_cache.size(2));
    tiling.embeddingSize = static_cast<uint32_t>(q.size(2));
    tiling.embeddingSizeV = static_cast<uint32_t>(out.size(2));
    tiling.blockSize = static_cast<uint32_t>(k_cache.size(1));
    tiling.maxNumBlocksPerBatch = static_cast<uint32_t>(block_table.size(1));
    const uint32_t groupSize = tiling.numHeads / tiling.kvHeads;
    const uint32_t kvTile =
        tiling.batch <= 4
            ? 1u
            : std::max<uint32_t>(
                  1u, std::min<uint32_t>(128u / groupSize, tiling.kvHeads));
    tiling.firstBatchTaskNum = (tiling.kvHeads + kvTile - 1u) / kvTile;
    tiling.totalTaskNum = tiling.batch * tiling.firstBatchTaskNum;
    tiling.scaleValue = static_cast<float>(
        softmax_scale.value_or(1.0 / std::sqrt(double(q.size(2)))));
    tiling.preToken = std::numeric_limits<int64_t>::max();
    tiling.nextToken = std::numeric_limits<int64_t>::max();
    tiling.qStride = static_cast<uint64_t>(q.stride(0));
    tiling.oStride = static_cast<uint64_t>(out.stride(0));
    if (!fai_tiling_uploaded_ ||
        std::memcmp(&tiling, &fai_tiling_cached_, sizeof(tiling)) != 0) {
      ascend::CheckAcl(aclrtMemcpy(fai_tiling_, sizeof(tiling), &tiling,
                                   sizeof(tiling), ACL_MEMCPY_HOST_TO_DEVICE),
                       "FAI paged attention tiling upload");
      fai_tiling_cached_ = tiling;
      fai_tiling_uploaded_ = true;
    }
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, kSegmentBytes * 4,
                                                    "fai_paged_decode");
    const auto ret = aclrtlaunch_infinilm_paged_attention_fai_bf16_i32(
        kAtlasA2BlockCount, stream, out.data(), const_cast<void*>(q.data()),
        const_cast<void*>(k_cache.data()), const_cast<void*>(v_cache.data()),
        const_cast<void*>(block_table.data()),
        const_cast<void*>(cache_seqlens.data()), tiling.scaleValue,
        size_t(q.size(1)), size_t(q.size(0)), size_t(k_cache.size(2)),
        size_t(q.size(2)), size_t(block_table.size(1)), size_t(k_cache.size(1)),
        q.stride(0), out.stride(0), arena.buf, fai_tiling_);
    ascend::CheckAcl(ret, "FAI paged attention execution");
  }

  bool CanRunPagedCustom(const Tensor q, const Tensor k_cache,
                         const Tensor v_cache,
                         const std::optional<Tensor>& cache_seqlens,
                         const std::optional<int64_t>& scalar_cache_seqlens,
                         const std::optional<Tensor>& block_table,
                         const Tensor out) const {
    return !scalar_cache_seqlens.has_value() && cache_seqlens.has_value() &&
           block_table.has_value() && !has_alibi_slopes_ &&
           cache_seqlens->dtype() == DataType::kInt32 &&
           cache_seqlens->IsContiguous() && q.ndim() == 3 && out.ndim() == 3 &&
           q.stride(1) == q.size(2) && q.stride(2) == 1 &&
           out.stride(1) == out.size(2) && out.stride(2) == 1 &&
           k_cache.IsContiguous() && v_cache.IsContiguous() &&
           q.dtype() == DataType::kBFloat16 &&
           q.dtype() == k_cache.dtype() && q.dtype() == v_cache.dtype();
  }

  static void RunPagedCustom(const Tensor q, const Tensor k_cache,
                             const Tensor v_cache, const Tensor cache_seqlens,
                             const Tensor block_table,
                             const std::optional<double> softmax_scale,
                             Tensor out, aclrtStream stream) {
    const int64_t num_seqs = static_cast<int64_t>(q.size(0));
    const int64_t num_heads = static_cast<int64_t>(q.size(1));
    const int64_t num_kv_heads = static_cast<int64_t>(k_cache.size(2));
    const int64_t head_size = static_cast<int64_t>(q.size(2));
    const int64_t max_blocks = static_cast<int64_t>(block_table.size(1));
    const int64_t page_size = static_cast<int64_t>(k_cache.size(1));
    const double default_scale =
        1.0 / std::sqrt(static_cast<double>(head_size));
    const auto scale =
        static_cast<float>(softmax_scale.value_or(default_scale));
    const int64_t block_num = num_seqs * num_heads;
    const auto ret =
        q.dtype() == DataType::kBFloat16
            ? aclrtlaunch_infinilm_paged_attention_bf16_i32(
                  static_cast<uint32_t>(block_num), stream, out.data(),
                  const_cast<void*>(q.data()),
                  const_cast<void*>(k_cache.data()),
                  const_cast<void*>(v_cache.data()),
                  const_cast<void*>(block_table.data()),
                  const_cast<void*>(cache_seqlens.data()), nullptr, false,
                  static_cast<size_t>(num_heads), static_cast<size_t>(num_seqs),
                  static_cast<size_t>(num_kv_heads),
                  static_cast<size_t>(head_size), scale,
                  static_cast<size_t>(max_blocks),
                  static_cast<size_t>(page_size),
                  static_cast<int64_t>(q.stride(0)),
                  static_cast<int64_t>(k_cache.stride(0)),
                  static_cast<int64_t>(k_cache.stride(1)),
                  static_cast<int64_t>(k_cache.stride(2)),
                  static_cast<int64_t>(v_cache.stride(0)),
                  static_cast<int64_t>(v_cache.stride(1)),
                  static_cast<int64_t>(v_cache.stride(2)),
                  static_cast<int64_t>(out.stride(0)),
                  static_cast<int64_t>(block_table.stride(0)),
                  static_cast<int64_t>(cache_seqlens.stride(0)))
            : aclrtlaunch_infinilm_paged_attention_f16_i32(
                  static_cast<uint32_t>(block_num), stream, out.data(),
                  const_cast<void*>(q.data()),
                  const_cast<void*>(k_cache.data()),
                  const_cast<void*>(v_cache.data()),
                  const_cast<void*>(block_table.data()),
                  const_cast<void*>(cache_seqlens.data()), nullptr, false,
                  static_cast<size_t>(num_heads), static_cast<size_t>(num_seqs),
                  static_cast<size_t>(num_kv_heads),
                  static_cast<size_t>(head_size), scale,
                  static_cast<size_t>(max_blocks),
                  static_cast<size_t>(page_size),
                  static_cast<int64_t>(q.stride(0)),
                  static_cast<int64_t>(k_cache.stride(0)),
                  static_cast<int64_t>(k_cache.stride(1)),
                  static_cast<int64_t>(k_cache.stride(2)),
                  static_cast<int64_t>(v_cache.stride(0)),
                  static_cast<int64_t>(v_cache.stride(1)),
                  static_cast<int64_t>(v_cache.stride(2)),
                  static_cast<int64_t>(out.stride(0)),
                  static_cast<int64_t>(block_table.stride(0)),
                  static_cast<int64_t>(cache_seqlens.stride(0)));
    ascend::CheckAcl(ret, "Ascend custom paged attention execution");
  }
#endif

  aclIntArray* MakeSeqLengths(
      const std::optional<Tensor>& cache_seqlens,
      const std::optional<int64_t>& scalar_cache_seqlens,
      aclrtStream stream) const {
    if (scalar_cache_seqlens.has_value()) {
      std::fill(seq_i64_host_.begin(), seq_i64_host_.end(),
                *scalar_cache_seqlens);
    } else if (cache_seqlens.has_value()) {
      auto bytes = seq_i32_host_.size() * sizeof(seq_i32_host_[0]);
      auto ret =
          aclrtMemcpyAsync(seq_i32_host_.data(), bytes, cache_seqlens->data(),
                           bytes, ACL_MEMCPY_DEVICE_TO_HOST, stream);
      assert(ret == ACL_SUCCESS &&
             "Ascend `FlashAttnWithKvcache` failed to copy sequence lengths");
      ret = aclrtSynchronizeStream(stream);
      assert(ret == ACL_SUCCESS &&
             "Ascend `FlashAttnWithKvcache` failed to synchronize lengths");
      std::transform(
          seq_i32_host_.begin(), seq_i32_host_.end(), seq_i64_host_.begin(),
          [](int32_t length) { return static_cast<int64_t>(length); });
    } else {
      return nullptr;
    }

    return aclCreateIntArray(seq_i64_host_.data(), seq_i64_host_.size());
  }

  static void ValidateRuntimeArguments(
      const std::optional<Tensor>& k, const std::optional<Tensor>& v,
      const std::optional<Tensor>& rotary_cos,
      const std::optional<Tensor>& rotary_sin,
      const std::optional<Tensor>& cache_batch_idx,
      const std::optional<Tensor>& cache_leftpad,
      const std::optional<Tensor>& alibi_slopes,
      const std::vector<int64_t>& window_size, double softcap,
      int64_t num_splits, bool return_softmax_lse,
      const std::optional<Tensor>& softmax_lse) {
    assert(!k.has_value() && !v.has_value() && !rotary_cos.has_value() &&
           !rotary_sin.has_value() && !cache_batch_idx.has_value() &&
           !cache_leftpad.has_value() && !alibi_slopes.has_value() &&
           "Ascend `FlashAttnWithKvcache` received an unsupported optional "
           "tensor");
    assert(window_size == std::vector<int64_t>({-1, -1}) && softcap == 0.0 &&
           num_splits == 0 && !return_softmax_lse && !softmax_lse.has_value() &&
           "Ascend `FlashAttnWithKvcache` received unsupported options");
  }

  enum class Kernel { kVendor, kFai, kPaged };
  Kernel kernel_{Kernel::kVendor};
  std::optional<Tensor> vendor_lengths_;
  std::shared_ptr<const int32_t> host_lengths_;
  bool paged_{false};
  bool is_causal_{false};
  mutable ascend::AclTensorCache query_cache_;
  mutable ascend::AclTensorCache out_cache_;
  mutable ascend::AclTensorCache block_table_cache_;
  void* fai_tiling_ = nullptr;
  mutable bool fai_tiling_uploaded_ = false;
  mutable InfinilmFaiTiling fai_tiling_cached_{};
  mutable std::vector<int32_t> seq_i32_host_;
  mutable std::vector<int64_t> seq_i64_host_;
  mutable std::array<char, 5> bsnd_layout_{'B', 'S', 'N', 'D', '\0'};
  mutable std::array<char, 5> bnsd_layout_{'B', 'N', 'S', 'D', '\0'};
};

}  // namespace infini::ops

#endif  // INFINI_OPS_ASCEND_FLASH_ATTN_WITH_KVCACHE_KERNEL_H_
