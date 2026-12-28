#include "linked/torch/hygon/ops/flash_attn_with_kvcache/flash_attn.h"

#include <c10/hip/HIPCachingAllocator.h>
#if __has_include(<ATen/hip/MemPool.h>)
#include <ATen/hip/MemPool.h>
#endif

#include "linked/torch/ops/flash_attn_with_kvcache.h"
#include "torch/hygon/c10.h"

// DTK FlashAttention out-variant, optional on images predating paged decode.
extern "C" void paged_attention(
    at::Tensor&, at::Tensor&, at::Tensor&, at::Tensor&, double, at::Tensor&,
    at::Tensor&, const std::optional<at::Tensor>&, const std::string&,
    const std::optional<at::Tensor>&, const std::optional<at::Tensor>&,
    const std::optional<at::Tensor>&, int, const std::optional<at::Tensor>&,
    int, int, int, bool) __attribute__((weak));

extern "C" std::vector<at::Tensor> mha_fwd_kvcache(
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
    int num_splits, const std::optional<at::Tensor>& s_aux);

namespace infini::ops::linked::torch::hygon {

struct FlashAttnKvcache : C10<Device::Type::kHygon> {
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
      int num_splits);
};

std::vector<at::Tensor> FlashAttnKvcache::Call(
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
  std::optional<at::Tensor> s_aux;
#ifdef INFINI_OPS_HYGON_PA28
  // Split each logical block into physical PA28 pages without copying KV.
  // Recompute the page IDs on the device so graph replay sees new blocks.
  auto keys = k_cache;
  auto values = v_cache;
  if (block_table && k_cache.dim() == 4) {
    constexpr int64_t kPageSize = 128;
    const auto block_size = k_cache.size(1);
    TORCH_CHECK(block_size > 0 && block_size % kPageSize == 0,
                "PA28 requires KV blocks divisible by 128");
    const auto pages = block_size / kPageSize;
    keys = k_cache.view({-1, kPageSize, k_cache.size(2), k_cache.size(3)});
    values = v_cache.view({-1, kPageSize, v_cache.size(2), v_cache.size(3)});
    auto offsets = at::arange(pages, block_table->options());
    block_table = (block_table->unsqueeze(-1) * pages + offsets).flatten(1);
  }
#else
  const auto& keys = k_cache;
  const auto& values = v_cache;
#endif
  return ::mha_fwd_kvcache(q, keys, values, k, v, cache_seqlens, rotary_cos,
                           rotary_sin, cache_batch_idx, cache_leftpad,
                           block_table, alibi_slopes, out, softmax_scale,
                           causal, window_size_left, window_size_right, softcap,
                           rotary_interleaved, num_splits, s_aux);
}

}  // namespace infini::ops::linked::torch::hygon

namespace infini::ops::linked::torch {

template class TorchFlashAttnWithKvcache<
    ::infini::ops::linked::torch::hygon::FlashAttnKvcache>;

}  // namespace infini::ops::linked::torch

namespace infini::ops {

Operator<FlashAttnWithKvcache, Device::Type::kHygon, 16>::Operator(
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
    std::optional<Tensor> softmax_lse)
    : FlashAttnWithKvcache(q, k_cache, v_cache, k, v, rotary_cos, rotary_sin,
                           cache_seqlens, cache_batch_idx, cache_leftpad,
                           block_table, alibi_slopes, softmax_scale, causal,
                           window_size, softcap, rotary_interleaved, num_splits,
                           return_softmax_lse, out, softmax_lse) {
  // Only legacy DTK accepts 64-token pages here. PA28 must go through
  // FlashAttnKvcache::Call for its 128-token page layout and block remap.
#ifndef INFINI_OPS_HYGON_PA28
  direct_paged_ =
      ::paged_attention != nullptr && cache_seqlens && block_table &&
      !cache_batch_idx && !cache_leftpad && !k && !v && !rotary_cos &&
      !rotary_sin && !alibi_slopes && !softmax_lse && !return_softmax_lse &&
      causal && softcap == 0.0 && num_splits == 0 && q.ndim() == 4 &&
      q.size(1) == 1 && q.size(3) == 128 && q.dtype() == DataType::kBFloat16 &&
      q.strides()[3] == 1 && q.strides()[2] == 128 &&
      (q.size(0) == 1 ||
       q.strides()[0] >= static_cast<int64_t>(q.size(2)) * 128) &&
      out.IsContiguous() && k_cache.IsContiguous() && v_cache.IsContiguous() &&
      k_cache.shape() == v_cache.shape() && k_cache.size(1) == 64 &&
      window_size == std::vector<int64_t>{-1, -1};
#endif
}

#if __has_include(<ATen/hip/MemPool.h>)
using HygonPool = at::cuda::MemPool;
namespace HygonAllocator = c10::cuda::CUDACachingAllocator;
#else
using HygonPool = c10::hip::MemPool;
namespace HygonAllocator = c10::hip::HIPCachingAllocator;
#endif

// The linked kernel allocates its output and scratch tensors through Torch.
// InfiniRT owns the HIP graph, so Torch cannot infer their replay lifetime.
// Keep the pool alive with the recorded operator, past the temporary tensors.
struct Operator<FlashAttnWithKvcache, Device::Type::kHygon, 16>::CapturePool {
  explicit CapturePool(int index, hipStream_t stream)
      : device(index), id(HygonPool::graph_pool_handle()) {
    HygonAllocator::beginAllocateToPool(
        device, id, [stream](hipStream_t s) { return s == stream; });
  }

  ~CapturePool() { HygonAllocator::releasePool(device, id); }

  struct Scope {
    CapturePool* pool;
    ~Scope() {
      if (pool) {
        HygonAllocator::endAllocateToPool(pool->device, pool->id);
      }
    }
  };

  c10::DeviceIndex device;
  c10::MempoolId_t id;
};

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
  using Delegate = linked::torch::TorchFlashAttnWithKvcache<
      linked::torch::hygon::FlashAttnKvcache>;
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
  if (direct_paged_) {
    using Backend = C10<Device::Type::kHygon>;
    const Backend::StreamGuard guard{
        Backend::GetStreamFromExternal(stream_, device_index_)};
    auto wrap = [&](const Tensor& tensor) {
      return ToAtenTensor<Device::Type::kHygon>(
          const_cast<void*>(tensor.data()), tensor.shape(), tensor.strides(),
          tensor.dtype(), device_index_);
    };
    auto qo = wrap(q), ko = wrap(k_cache), vo = wrap(v_cache),
         result = wrap(out);
    auto table = wrap(*block_table), lens = wrap(*cache_seqlens);
    ::paged_attention(result, qo, ko, vo,
                      softmax_scale.value_or(1.0 / std::sqrt(head_size_)),
                      table, lens, {}, "", {}, {}, {},
                      static_cast<int>(table.size(1) * ko.size(1)), {},
                      2 /* BSHD */, -1, -1, true);
    return;
  }
  using Delegate = linked::torch::TorchFlashAttnWithKvcache<
      linked::torch::hygon::FlashAttnKvcache>;
  if (!delegate_) {
    delegate_ = std::make_unique<Delegate>(
        q, k_cache, v_cache, k, v, rotary_cos, rotary_sin, cache_seqlens,
        cache_batch_idx, cache_leftpad, block_table, alibi_slopes,
        softmax_scale, causal, window_size, softcap, rotary_interleaved,
        num_splits, return_softmax_lse, out, softmax_lse);
  }
  delegate_->set_stream(stream_);
  CapturePool::Scope scope{nullptr};
  if (stream_ && capture_safe()) {
    auto stream = reinterpret_cast<hipStream_t>(stream_);
    hipStreamCaptureStatus status;
#if __has_include(<ATen/hip/MemPool.h>)
    C10_CUDA_CHECK(hipStreamIsCapturing(stream, &status));
#else
    C10_HIP_CHECK(hipStreamIsCapturing(stream, &status));
#endif
    if (status == hipStreamCaptureStatusActive) {
      capture_pool_ = std::make_shared<CapturePool>(device_index_, stream);
      scope.pool = capture_pool_.get();
    }
  }
  (*delegate_)(q, k_cache, v_cache, k, v, rotary_cos, rotary_sin, cache_seqlens,
               cache_batch_idx, cache_leftpad, block_table, alibi_slopes,
               softmax_scale, causal, window_size, softcap, rotary_interleaved,
               num_splits, return_softmax_lse, out, softmax_lse);
}

}  // namespace infini::ops
