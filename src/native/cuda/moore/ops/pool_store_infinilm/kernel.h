#pragma once
#include "base/pool_store_infinilm.h"
#include "kernel.cuh"
#include "native/cuda/moore/qk_norm_rope.cuh"
namespace infini::ops {
namespace moore_kv_compress_detail {
struct PoolTail {
  PoolView main, idx;
  __device__ __forceinline__ void operator()(int local, const int* starts,
                                             const int* slots, int count,
                                             const float* table) const {
    const int b = local / 2;
    if (local % 2)
      PoolOne<4, 128, float, 512>(idx, b, count, starts[b], slots[b], table);
    else
      PoolOne<4, 512, B, 512>(main, b, count, starts[b], slots[b], table);
  }
};
}  // namespace moore_kv_compress_detail
template <>
class Operator<PoolStoreInfinilm, Device::Type::kMoore>
    : public PoolStoreInfinilm {
 public:
  using PoolStoreInfinilm::PoolStoreInfinilm;
  bool capture_safe() const override { return true; }
  void operator()(const Tensor projected, const Tensor ape, const Tensor weight,
                  const Tensor starts, const Tensor slots, const Tensor table,
                  float eps, int64_t capacity, int64_t page_size,
                  Tensor kv_state, Tensor score_state,
                  Tensor cache) const override {
    using namespace moore_kv_compress_detail;
    const auto view =
        MakeView(projected, 512, ape, weight, kv_state, score_state, cache,
                 nullptr, capacity, page_size, eps);
    PoolStore<128, 512, B>
        <<<starts.numel(), 512, 0, static_cast<musaStream_t>(stream_)>>>(
            view, static_cast<const int*>(starts.data()),
            static_cast<const int*>(slots.data()),
            projected.size(0) / starts.numel(),
            static_cast<const float*>(table.data()));
    if (musaGetLastError() != musaSuccess)
      throw std::runtime_error("Moore pool store failed");
  }
  void operator()(const Tensor projected, const Tensor ape, const Tensor weight,
                  const Tensor starts, const Tensor slots, const Tensor table,
                  float eps, int64_t capacity, int64_t page_size,
                  Tensor kv_state, Tensor score_state, Tensor cache,
                  const Tensor index, const Tensor index_ape,
                  const Tensor index_weight, int64_t index_capacity,
                  Tensor index_kv, Tensor index_score, Tensor keys,
                  Tensor scales) const override {
    using namespace moore_kv_compress_detail;
    const auto main =
        MakeView(projected, 1024, ape, weight, kv_state, score_state, cache,
                 nullptr, capacity, page_size, eps);
    const auto idx = MakeView(
        index, 256, index_ape, index_weight, index_kv, index_score, keys,
        static_cast<float*>(scales.data()), index_capacity, 1, eps);
    PoolPair<<<2 * starts.numel(), 512, 0,
               static_cast<musaStream_t>(stream_)>>>(
        main, idx, static_cast<const int*>(starts.data()),
        static_cast<const int*>(slots.data()),
        projected.size(0) / starts.numel(),
        static_cast<const float*>(table.data()));
    if (musaGetLastError() != musaSuccess)
      throw std::runtime_error("Moore paired pool store failed");
  }

  void operator()(const Tensor projected, const Tensor ape, const Tensor weight,
                  const Tensor starts, const Tensor slots, const Tensor table,
                  float eps, int64_t capacity, int64_t page_size,
                  Tensor kv_state, Tensor score_state, Tensor cache,
                  const Tensor index, const Tensor index_ape,
                  const Tensor index_weight, int64_t index_capacity,
                  Tensor index_kv, Tensor index_score, Tensor keys,
                  Tensor scales, const std::vector<Tensor> queries,
                  std::vector<Tensor> outputs) const override {
    using namespace moore_kv_compress_detail;
    const auto main =
        MakeView(projected, 1024, ape, weight, kv_state, score_state, cache,
                 nullptr, capacity, page_size, eps);
    const auto idx = MakeView(
        index, 256, index_ape, index_weight, index_kv, index_score, keys,
        static_cast<float*>(scales.data()), index_capacity, 1, eps);
    const auto tokens = queries[0].size(0), heads = queries[0].size(1);
    moore_qk_norm_rope_detail::fused<true, true, PoolTail>
        <<<tokens*(heads + 1) + 10 * starts.numel(), 512, 0,
           static_cast<musaStream_t>(stream_)>>>(
            static_cast<const B*>(queries[0].data()),
            static_cast<const B*>(queries[1].data()),
            static_cast<const B*>(queries[2].data()),
            static_cast<const int64_t*>(queries[3].data()),
            static_cast<const float*>(table.data()),
            static_cast<B*>(outputs[0].data()), nullptr, heads,
            queries[1].stride(0), eps, static_cast<const int*>(starts.data()),
            static_cast<const int*>(slots.data()), tokens / slots.numel(),
            static_cast<uint8_t*>(outputs[1].data()), outputs[1].size(0),
            outputs[1].stride(0), static_cast<const B*>(queries[4].data()),
            static_cast<const float*>(queries[5].data()),
            static_cast<const float*>(queries[6].data()),
            static_cast<uint8_t*>(outputs[2].data()),
            static_cast<float*>(outputs[3].data()), queries[5].stride(0),
            tokens, PoolTail{main, idx});
    if (musaGetLastError() != musaSuccess)
      throw std::runtime_error("Moore query and pool store failed");
  }

 private:
  static moore_kv_compress_detail::PoolView MakeView(
      const Tensor x, size_t width, const Tensor ape, const Tensor weight,
      Tensor kv, Tensor score, Tensor cache, float* scales, int64_t capacity,
      int64_t page_size, float eps) {
    const auto* p = static_cast<const float*>(x.data());
    return {p,
            p + width,
            static_cast<const float*>(ape.data()),
            weight.data(),
            static_cast<float*>(kv.data()),
            static_cast<float*>(score.data()),
            static_cast<uint8_t*>(cache.data()),
            scales,
            capacity,
            static_cast<size_t>(x.stride(0)),
            static_cast<size_t>(kv.stride(0)),
            static_cast<size_t>(score.stride(0)),
            cache.size(0),
            static_cast<size_t>(page_size),
            static_cast<size_t>(cache.stride(0)),
            eps};
  }
};
}  // namespace infini::ops
