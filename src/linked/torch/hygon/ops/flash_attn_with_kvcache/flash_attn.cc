#include "linked/torch/hygon/ops/flash_attn_with_kvcache/flash_attn.h"

#include <c10/hip/HIPCachingAllocator.h>
#if __has_include(<ATen/dtk_macros.h>) && __has_include(<ATen/hip/MemPool.h>)
#include <ATen/hip/MemPool.h>
#endif

#include "linked/torch/ops/flash_attn_with_kvcache.h"
#include "torch/hygon/c10.h"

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
  return ::mha_fwd_kvcache(q, k_cache, v_cache, k, v, cache_seqlens, rotary_cos,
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

// DTK 26.10 retains CUDA namespaces in its HIP allocator headers.
#if __has_include(<ATen/dtk_macros.h>) && __has_include(<ATen/hip/MemPool.h>)
using GraphPool = at::cuda::MemPool;
namespace GraphAllocator = c10::cuda::CUDACachingAllocator;
#else
using GraphPool = c10::hip::MemPool;
namespace GraphAllocator = c10::hip::HIPCachingAllocator;
#endif

// The linked kernel allocates its output and scratch tensors through Torch.
// InfiniRT owns the HIP graph, so Torch cannot infer their replay lifetime.
// Keep the pool alive with the recorded operator, past the temporary tensors.
struct Operator<FlashAttnWithKvcache, Device::Type::kHygon, 16>::CapturePool {
  explicit CapturePool(int index, hipStream_t stream)
      : device(index), id(GraphPool::graph_pool_handle()) {
    GraphAllocator::beginAllocateToPool(
        device, id, [stream](hipStream_t s) { return s == stream; });
  }

  ~CapturePool() { GraphAllocator::releasePool(device, id); }

  struct Scope {
    CapturePool* pool;
    ~Scope() {
      if (pool) {
        GraphAllocator::endAllocateToPool(pool->device,
                                                         pool->id);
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
    C10_HIP_CHECK(hipStreamIsCapturing(stream, &status));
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
