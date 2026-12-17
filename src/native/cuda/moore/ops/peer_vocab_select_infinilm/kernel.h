#pragma once
#include "base/peer_vocab_select_infinilm.h"

namespace infini::ops {
namespace moore_peer_vocab {
void Launch(const void* candidates, int64_t width, void* signals,
            int64_t group_id, int rank, void* out, size_t rows, void* stream);
}
template <>
class Operator<PeerVocabSelectInfinilm, Device::Type::kMoore>
    : public PeerVocabSelectInfinilm {
 public:
  using PeerVocabSelectInfinilm::PeerVocabSelectInfinilm;
  bool capture_safe() const override { return true; }
  static bool supports(const Tensor candidates, const int64_t width,
                       Tensor signals, const int64_t group_id,
                       const int64_t rank, Tensor out) {
    const auto n = out.numel();
    return n && n <= 32 && rank >= 0 && rank < 8 && group_id > 0 &&
           width > 0 && width <= (1 << 24) &&
           candidates.device().type() == Device::Type::kMoore &&
           candidates.device() == out.device() &&
           signals.device() == out.device() && signals.IsContiguous() &&
           signals.shape() == Tensor::Shape{kSignalWords} &&
           signals.dtype() == DataType::kInt32 &&
           candidates.dtype() == DataType::kFloat32 &&
           candidates.shape() == Tensor::Shape{n, 8, 2} &&
           candidates.IsContiguous() && out.IsContiguous() &&
           out.dtype() == DataType::kInt64;
  }
  void operator()(const Tensor candidates, const int64_t width, Tensor signals,
                  const int64_t group_id, const int64_t rank,
                  Tensor out) const override {
    moore_peer_vocab::Launch(candidates.data(), width, signals.data(),
                             group_id, rank, out.data(), out.numel(), stream_);
  }
};
}  // namespace infini::ops
