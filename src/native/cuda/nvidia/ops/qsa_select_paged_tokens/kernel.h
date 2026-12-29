#ifndef INFINI_OPS_NVIDIA_QSA_SELECT_PAGED_TOKENS_H_KERNEL_
#define INFINI_OPS_NVIDIA_QSA_SELECT_PAGED_TOKENS_H_KERNEL_
#include "base/qsa_select_paged_tokens.h"
#include "native/cuda/load_packed.cuh"
#include "native/cuda/nvidia/ops/qsa_select_paged_tokens/kernel.cuh"
#include "native/cuda/nvidia/runtime_.h"

namespace infini::ops {

template <>
class Operator<QsaSelectPagedTokens, Device::Type::kNvidia>
    : public QsaSelectPagedTokens {
  using Backend = Runtime<Device::Type::kNvidia>;

 public:
  using QsaSelectPagedTokens::QsaSelectPagedTokens;

  void operator()(Tensor q, Tensor k_cache, Tensor page_table,
                  Tensor token_to_req, Tensor query_positions,
                  Tensor sequence_lengths, int64_t token_topk,
                  int64_t compress_ratio, bool single_row_decode,
                  std::optional<int64_t> max_seq_len, bool has_prefill,
                  Tensor out) const override {
    auto stream = static_cast<typename Backend::Stream>(stream_);

    if (q.size(1) != qsa::kIndexHeads || q.size(2) != qsa::kIndexDim ||
        token_topk != qsa::kBudget || compress_ratio != qsa::kGroup)
      INFINI_OPS_INVALID("Unsupported NVIDIA QSA index geometry or budget");
    if (!q.size(0)) return;
    const auto capacity = page_table.size(1) * k_cache.size(1);
    const size_t width =
        max_seq_len ? std::min<size_t>(capacity,
                                       (*max_seq_len - 1) / compress_ratio + 1)
                    : capacity;
    if (width > 4096)
      INFINI_OPS_INVALID(
          "NVIDIA QSA selection supports at most 4096 compressed groups");
    using namespace qsa_index;
    const int warps = single_row_decode && !has_prefill ? 4 : 8;
    select_logical<<<q.size(0), 256, width * sizeof(float), stream>>>(
        static_cast<const B*>(q.data()), static_cast<const B*>(k_cache.data()),
        static_cast<const int*>(page_table.data()),
        static_cast<const int*>(token_to_req.data()),
        static_cast<const int*>(query_positions.data()),
        static_cast<const int*>(sequence_lengths.data()), page_table.size(0),
        page_table.size(1), k_cache.size(0), k_cache.size(1), width, warps,
        static_cast<int*>(out.data()));
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor projection, Tensor q_weight, Tensor k_weight,
                  Tensor positions, Tensor lengths, Tensor offsets,
                  Tensor table, Tensor slots, float eps, float theta,
                  bool prepare_only, Tensor cache, Tensor scores,
                  Tensor indices) const override {
    auto stream = static_cast<typename Backend::Stream>(stream_);
    using namespace qsa_index;
    if (!Aligned16(cache.data()))
      INFINI_OPS_INVALID("QSA cache requires 16-byte alignment");
    int n = projection.size(0), pitch = positions.numel() == n ? 0 : n;
    Pages p{static_cast<int*>(lengths.data()),
            static_cast<int*>(offsets.data()),
            static_cast<int*>(table.data()),
            int(table.stride(0)),
            int(cache.size(1)),
            int(lengths.numel()),
            n};
    prepare<<<(n + 3) / 4, 128, 0, stream>>>(
        static_cast<B*>(projection.data()), static_cast<B*>(k_weight.data()),
        static_cast<int64_t*>(positions.data()), pitch,
        static_cast<int64_t*>(slots.data()), static_cast<B*>(cache.data()), n,
        eps, theta);
    if (!prepare_only) {
      score_keys<<<dim3(n, n <= 8 ? 64 : 8), 256, 0, stream>>>(
          static_cast<B*>(projection.data()), static_cast<B*>(q_weight.data()),
          static_cast<int64_t*>(positions.data()), pitch, p,
          static_cast<B*>(cache.data()), static_cast<float*>(scores.data()),
          scores.size(1), eps, theta);
      choose<<<n, 256, 0, stream>>>(p, static_cast<float*>(scores.data()),
                                    scores.size(1),
                                    static_cast<int*>(indices.data()));
    }
  }
};

}  // namespace infini::ops
#endif
