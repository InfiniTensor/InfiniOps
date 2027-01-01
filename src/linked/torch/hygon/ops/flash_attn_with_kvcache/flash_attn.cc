#include <dlfcn.h>
#include "linked/torch/hygon/ops/flash_attn_with_kvcache/flash_attn.h"

#include <c10/hip/HIPCachingAllocator.h>
#include <map>
#include <memory>
#include <utility>
#if __has_include(<ATen/hip/MemPool.h>)
#include <ATen/hip/MemPool.h>
#endif

#include "linked/torch/ops/flash_attn_with_kvcache.h"
#include "torch/hygon/c10.h"

extern "C" std::vector<at::Tensor> mha_varlen_fwd(
    at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    std::optional<at::Tensor>& out, const at::Tensor& cu_seqlens_q,
    const at::Tensor& cu_seqlens_k, std::optional<at::Tensor>& seqused_k,
    std::optional<const at::Tensor>& leftpad_k,
    std::optional<at::Tensor>& block_table,
    std::optional<at::Tensor>& alibi_slopes, int max_seqlen_q, int max_seqlen_k,
    float dropout_p, float softmax_scale, bool zero_tensors, bool causal,
    int window_size_left, int window_size_right, float softcap,
    bool return_softmax, std::optional<at::Tensor> q_descale,
    std::optional<at::Tensor> k_descale, std::optional<at::Tensor> v_descale,
    std::optional<at::Generator> generator,
    const std::optional<at::Tensor>& s_aux);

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
    // The owning decode plan holds both tables through graph destruction.
    // Restrict the binding to a matching TP capture scope or VideoNSA replay.
    using Lookup=int*(*)(const void*,int,int,int,int);
    static Lookup lookup=reinterpret_cast<Lookup>(dlsym(RTLD_DEFAULT,"bw_lookup"));
    const auto block_size=k_cache.size(1);
    const bool small_pages = q.dim()==4 && ((q.size(2)==28 && q.size(0)>=8) ||
        (std::getenv("BW_PA64") && (q.size(0)>=(std::getenv("BW_SPLIT4") ? 14 : 8) || block_size==512)));
    int ratio=0;
    int* expanded=nullptr;
    if(std::getenv("BW_PAGE") && lookup && (block_size==256 || block_size==512) && q.dim()==4 && q.size(1)==1 &&
       (q.size(2)==28 || q.size(2)==8 || q.size(2)==4) && k_cache.size(3)==128 && block_table->dim()==2 &&
       block_table->scalar_type()==at::kInt && block_table->is_contiguous()){
        ratio=block_size/(small_pages ? 64 : 128);
        expanded=lookup(block_table->data_ptr(),block_table->get_device(),block_table->size(0),block_table->size(1),ratio);
        if(!expanded && block_size==256 && q.size(2)==28 && q.size(0)==4 && std::getenv("BW_LONG_GQA")){
            ratio=4;
            expanded=lookup(block_table->data_ptr(),block_table->get_device(),block_table->size(0),block_table->size(1),ratio);
        }
    }
    // A 64-token logical block can be consumed directly by PA28. Keep
    // the original table and its lifetime, with no per-layer page math.
    const bool direct64 = block_size == 64 && q.dim() == 4 && q.size(2) == 4 &&
                          k_cache.size(2) == 1 && std::getenv("BW_SPLIT4");
    const bool split64 = std::getenv("BW_SPLIT4") && q.size(2) == 4 &&
                         q.size(0) >= 14 && k_cache.size(2) == 1;
    const int64_t kPageSize = expanded ? block_size / ratio : ((direct64 || split64) ? 64 : 128);
    TORCH_CHECK(block_size > 0 && block_size % kPageSize == 0,
                "PA28 requires KV blocks divisible by the physical page size ", kPageSize);
    const auto pages = block_size / kPageSize;
    keys = k_cache.view({-1, kPageSize, k_cache.size(2), k_cache.size(3)});
    values = v_cache.view({-1, kPageSize, v_cache.size(2), v_cache.size(3)});
    if(expanded){
      block_table=at::from_blob(expanded,{block_table->size(0),block_table->size(1)*pages},block_table->options());
    } else if (pages > 1) {
        auto offsets = at::arange(pages, block_table->options());
        block_table = (block_table->unsqueeze(-1) * pages + offsets).flatten(1);
    }
    // Decode-only D128, Qwen3 TP8 with one KV head. The same stream writes
    // the shared query offsets and the physical table on each graph replay.
    if(kPageSize==64 && q.size(2)==4 && keys.size(2)==1 &&
       q.size(0)>=14 && q.size(0)<=16 && q.is_contiguous() &&
       q.scalar_type()==at::kBFloat16 && cache_seqlens && !k && !v &&
       !cache_leftpad && !cache_batch_idx && !rotary_cos && !rotary_sin &&
       !alibi_slopes && !out && softcap==0 && window_size_left==-1 &&
       (window_size_right==-1 || window_size_right==0) && std::getenv("BW_SPLIT4")){
        using Offsets=int*(*)(const void*,int);
        static auto get_offsets=reinterpret_cast<Offsets>(dlsym(RTLD_DEFAULT,"bw_cu4"));
        int* data=expanded && get_offsets?get_offsets(expanded,int(q.size(0))):nullptr;
        TORCH_CHECK(!expanded||data,"Missing query offsets for BW_SPLIT4");
        auto cu=expanded?at::from_blob(data,{q.size(0)+1},block_table->options()):at::arange(q.size(0)+1,block_table->options());
        auto query=q.view({q.size(0),q.size(2),128});
        std::optional<at::Tensor> lengths=*cache_seqlens;
        std::optional<const at::Tensor> no_left;
        out=at::empty_like(query);
        auto result=::mha_varlen_fwd(query,keys,values,out,cu,cu,lengths,no_left,block_table,
            alibi_slopes,1,int(block_table->size(1)*64),0.f,softmax_scale,false,causal,
            window_size_left,window_size_right,0.f,false,std::nullopt,std::nullopt,
            std::nullopt,std::nullopt,s_aux);
        TORCH_CHECK(result.size()>=6,"BW_SPLIT4 output ABI mismatch");
        static thread_local bool seen[2]={};
        int phase=expanded?1:0;
        if(!seen[phase]){
            fprintf(stderr,"BW_SPLIT5 shared=%d rows=%ld pages=%ld output=%ld lse=%ld\n",
                    phase,q.size(0),block_table->size(1),result[0].numel(),
                    result[5].defined()?result[5].numel():-1L);
            seen[phase]=true;
        }
        // Return the output view. Keep packed LSE only if the backend
        // supplies the exact per-row/per-head cardinality.
        auto lse=result[5];
        if(lse.defined() && lse.numel()==q.size(0)*q.size(2)){
            lse=lse.view({q.size(2),q.size(0)}).transpose(0,1).unsqueeze(-1);
        }
        return {result[0].view(q.sizes()),lse};
    }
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
  // Only for the single-stream serial TP worker in this profile.
  // The caller owns the attention output. Each PA28 call has released its
  // stream-local temporary tensors before the next layer starts.
  using PoolId = c10::MempoolId_t;
  static std::shared_ptr<PoolId> serial_handle(int index, hipStream_t stream) {
    if (!std::getenv("BW_SERIAL_POOL")) {
      return std::make_shared<PoolId>(HygonPool::graph_pool_handle());
    }
    using Key = std::pair<int, hipStream_t>;
    static thread_local std::map<Key, std::weak_ptr<PoolId>> handles;
    auto& saved = handles[Key{index, stream}];
    auto owner = saved.lock();
    if (!owner) {
      owner = std::make_shared<PoolId>(HygonPool::graph_pool_handle());
      saved = owner;
    }
    return owner;
  }

  explicit CapturePool(int index, hipStream_t stream)
      : device(index), owner(serial_handle(index, stream)), id(*owner) {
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
  std::shared_ptr<PoolId> owner;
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
