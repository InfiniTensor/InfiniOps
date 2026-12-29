#ifndef INFINI_OPS_NVIDIA_QSA_SPARSE_PAGED_ATTENTION_H_KERNEL_
#define INFINI_OPS_NVIDIA_QSA_SPARSE_PAGED_ATTENTION_H_KERNEL_
#include "base/qsa_sparse_paged_attention.h"
#include "native/cuda/load_packed.cuh"
#include "native/cuda/nvidia/ops/qsa_sparse_paged_attention/kernel.cuh"
#include "native/cuda/nvidia/runtime_.h"

namespace infini::ops {

template <>
class Operator<QsaSparsePagedAttention, Device::Type::kNvidia>
    : public QsaSparsePagedAttention {
  using Backend = Runtime<Device::Type::kNvidia>;

 public:
  using QsaSparsePagedAttention::QsaSparsePagedAttention;

  void operator()(Tensor q, Tensor k_cache, Tensor v_cache,
                  Tensor logical_indices, Tensor block_table,
                  Tensor token_to_req, Tensor out) const override {
    auto stream = static_cast<typename Backend::Stream>(stream_);

    if (q.size(2) != qsa::kHeadDim || q.size(1) != 8 * k_cache.size(2))
      INFINI_OPS_INVALID("Unsupported NVIDIA QSA head geometry");
    if (!q.size(0)) return;
    using namespace qsa_sparse_paged_attention;
    check_device(q, k_cache, v_cache);
    LogicalPages pages{static_cast<const int*>(block_table.data()),
                       static_cast<const int*>(token_to_req.data()),
                       int(block_table.size(0)),
                       int(block_table.size(1)),
                       int(k_cache.size(0)),
                       int(k_cache.size(1)),
                       int(logical_indices.size(1))};
    tiled<true><<<dim3(q.size(0), 1, k_cache.size(2)), 32, 0, stream>>>(
        static_cast<const B*>(q.data()), static_cast<const B*>(k_cache.data()),
        static_cast<const B*>(v_cache.data()),
        static_cast<const int*>(logical_indices.data()), nullptr, pages,
        static_cast<B*>(out.data()));
  }

  template <typename... Tail>
  static bool supports(const Tensor& q, const Tail&...) {
    const auto device = q.device();
    return device.type() == Device::Type::kNvidia &&
           HasComputeCapabilityMajor(device.index(), 8);
  }

  static void check_device(const Tensor& q, const Tensor& k, const Tensor& v) {
    if (!supports(q)) INFINI_OPS_INVALID("QSA requires SM80 or newer");
    if (reinterpret_cast<uintptr_t>(q.data()) % alignof(uint32_t) ||
        !Aligned16(k.data()) || !Aligned16(v.data()))
      INFINI_OPS_INVALID("QSA requires aligned Q, K and V storage");
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor query, Tensor kv, Tensor indices, Tensor partial,
                  Tensor output) const override {
    auto stream = static_cast<typename Backend::Stream>(stream_);
    using namespace qsa_sparse_paged_attention;
    int n = query.size(0), h = query.size(1), splits = partial.size(1);
    if (query.size(1) != 8 * kv.size(3))
      INFINI_OPS_INVALID("NVIDIA QSA requires eight query heads per KV head");
    check_device(query, kv, kv);
    if (partial.size(1) % kWarps || partial.size(1) > kMaxSplits)
      INFINI_OPS_INVALID(
          "NVIDIA QSA requires a multiple of four splits up to 64");
    tiled<false><<<dim3(n, splits / kWarps, h / 8), 128, 0, stream>>>(
        static_cast<B*>(query.data()), static_cast<B*>(kv.data()),
        static_cast<B*>(kv.data()) + kv.numel() / 2,
        static_cast<int*>(indices.data()), static_cast<float*>(partial.data()));
    merge<<<n * h, qsa::kHeadDim, 0, stream>>>(
        static_cast<float*>(partial.data()), splits,
        static_cast<B*>(output.data()));
  }
};

}  // namespace infini::ops
#endif
