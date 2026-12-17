#ifndef INFINI_OPS_MOORE_KV_COMPRESS_COMMIT_INFINILM_KERNEL_H_
#define INFINI_OPS_MOORE_KV_COMPRESS_COMMIT_INFINILM_KERNEL_H_

#include <musa_runtime.h>

#include "base/kv_compress_commit_infinilm.h"
#include "kernel.cuh"

namespace infini::ops {

template <>
class Operator<KvCompressCommitInfinilm, Device::Type::kMoore>
    : public KvCompressCommitInfinilm {
 public:
  using KvCompressCommitInfinilm::KvCompressCommitInfinilm;
  void operator()(const std::vector<Tensor> saved_kv,
                  const std::vector<Tensor> saved_scores,
                  const std::vector<Tensor> kv,
                  const std::vector<Tensor> scores,
                  const std::vector<Tensor> ape,
                  const std::vector<Tensor> accepted,
                  const std::vector<int64_t> starts,
                  std::vector<Tensor> kv_states,
                  std::vector<Tensor> score_states) const override {
    for (size_t begin = 0; begin < kv.size(); begin += 32) {
      moore_kv_compress_commit_infinilm_detail::Batch batch{};
      const auto count = std::min<size_t>(32, kv.size() - begin);
      size_t elements = 0;
      for (size_t i = 0; i < count; ++i) {
        const auto j = begin + i;
        batch.states[i] = {static_cast<const float*>(saved_kv[j].data()),
                           static_cast<const float*>(saved_scores[j].data()),
                           static_cast<const float*>(kv[j].data()),
                           static_cast<const float*>(scores[j].data()),
                           static_cast<const float*>(ape[j].data()),
                           static_cast<const int64_t*>(accepted[j].data()),
                           static_cast<float*>(kv_states[j].data()),
                           static_cast<float*>(score_states[j].data()),
                           starts[j],
                           static_cast<size_t>(kv[j].stride(0)),
                           static_cast<size_t>(scores[j].stride(0)),
                           kv[j].size(1),
                           ape[j].size(0)};
        const auto ratio = ape[j].size(0);
        elements =
            std::max(elements, kv[j].size(1) * ratio * (ratio == 4 ? 2 : 1));
      }
      moore_kv_compress_commit_infinilm_detail::
          Commit<<<dim3((elements + 255) / 256, count), 256, 0,
                   static_cast<musaStream_t>(stream_)>>>(batch);
    }
    const auto status = musaGetLastError();
    assert(status == musaSuccess);
  }
};
}  // namespace infini::ops
#endif
