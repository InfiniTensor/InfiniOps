#ifndef INFINI_OPS_BASE_PEER_VOCAB_SELECT_INFINILM_H_
#define INFINI_OPS_BASE_PEER_VOCAB_SELECT_INFINILM_H_

#include "operator.h"

namespace infini::ops {
// Internal TP selection. Each rank supplies its own column of score/index
// pairs. Peer loads and the final stable argmax share a single launch.
class PeerVocabSelectInfinilm : public Operator<PeerVocabSelectInfinilm> {
 public:
  static constexpr size_t kSignalWords = 3 * 32 * 8;
  PeerVocabSelectInfinilm(const Tensor candidates, const int64_t width,
                          Tensor signals, const int64_t group_id,
                          const int64_t rank, Tensor out) {}
  virtual void operator()(const Tensor candidates, const int64_t width,
                          Tensor signals, const int64_t group_id,
                          const int64_t rank, Tensor out) const = 0;
};
}  // namespace infini::ops
#endif
