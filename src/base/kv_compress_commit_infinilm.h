#ifndef INFINI_OPS_BASE_KV_COMPRESS_COMMIT_INFINILM_H_
#define INFINI_OPS_BASE_KV_COMPRESS_COMMIT_INFINILM_H_

#include "operator.h"

namespace infini::ops {
// Restore pooling checkpoints and advance each state by its accepted prefix.
// Compressed output rows have already been published during verification.
class KvCompressCommitInfinilm : public Operator<KvCompressCommitInfinilm> {
 public:
  KvCompressCommitInfinilm(
      const std::vector<Tensor> saved_kv,
      const std::vector<Tensor> saved_scores, const std::vector<Tensor> kv,
      const std::vector<Tensor> scores, const std::vector<Tensor> ape,
      const std::vector<Tensor> accepted, const std::vector<int64_t> starts,
      std::vector<Tensor> kv_states, std::vector<Tensor> score_states) {
    const auto n = kv.size();
    assert(saved_kv.size() == n && saved_scores.size() == n &&
           scores.size() == n);
    assert(ape.size() == n && starts.size() == n && accepted.size() == n);
    assert(kv_states.size() == n && score_states.size() == n);
    for (size_t i = 0; i < n; ++i) {
      const auto ratio = ape[i].size(0), width = kv[i].size(1);
      assert((ratio == 4 || ratio == 128) && starts[i] >= 0);
      assert(kv[i].ndim() == 2 && kv[i].shape() == scores[i].shape());
      assert(ape[i].ndim() == 2 && ape[i].size(1) == width);
      assert((kv_states[i].shape() ==
              Tensor::Shape{ratio * (ratio == 4 ? 2 : 1), width}));
      for (const auto t : {saved_kv[i], saved_scores[i], score_states[i]})
        assert(t.shape() == kv_states[i].shape());
      for (const auto t : {kv[i], scores[i]})
        assert(t.stride(1) == 1 && t.stride(0) >= width);
      for (const auto t : {saved_kv[i], saved_scores[i], ape[i], kv_states[i],
                           score_states[i]})
        assert(t.IsContiguous());
      for (const auto t : {saved_kv[i], saved_scores[i], kv[i], scores[i],
                           ape[i], kv_states[i], score_states[i]})
        assert(t.dtype() == DataType::kFloat32 &&
               t.device() == kv.front().device());
      assert(accepted[i].dtype() == DataType::kInt64 &&
             accepted[i].numel() == 1);
      assert(accepted[i].device() == kv.front().device());
    }
  }
  virtual void operator()(const std::vector<Tensor> saved_kv,
                          const std::vector<Tensor> saved_scores,
                          const std::vector<Tensor> kv,
                          const std::vector<Tensor> scores,
                          const std::vector<Tensor> ape,
                          const std::vector<Tensor> accepted,
                          const std::vector<int64_t> starts,
                          std::vector<Tensor> kv_states,
                          std::vector<Tensor> score_states) const = 0;
};
}  // namespace infini::ops
#endif
