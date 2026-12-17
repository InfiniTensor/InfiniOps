#pragma once
#include "base/all_reduce_mhc_post_infinilm.h"
#include "common/mhc.h"

namespace infini::ops {

namespace moore_reduce_post {
void Launch(const void* input, const void* residual, const void* post,
            const void* comb, void* signals, int64_t group_id, int rank,
            void* output, size_t rows, void* stream);
}

template <>
class Operator<AllReduceMhcPostInfinilm, Device::Type::kMoore>
    : public AllReduceMhcPostInfinilm {
 public:
  using AllReduceMhcPostInfinilm::AllReduceMhcPostInfinilm;
  bool capture_safe() const override { return true; }

  static bool supports(const Tensor x, const Tensor residual,
                       const Tensor post, const Tensor comb,
                       Tensor signals, const int64_t group_id,
                       const int64_t rank, Tensor out) {
    if (x.ndim() != 2 || x.size(1) != 4096 || group_id <= 0 || rank < 0 ||
        rank >= 8 || x.device().type() != Device::Type::kMoore)
      return false;
    for (const auto& t : {x, residual, post, comb, signals, out})
      if (t.device() != x.device() || !t.IsContiguous()) return false;
    const auto n = x.size(0);
    return (n == 4 || n == 8 || n == 16 || n == 32) &&
           x.dtype() == DataType::kBFloat16 &&
           residual.dtype() == x.dtype() && out.dtype() == x.dtype() &&
           residual.shape() == Tensor::Shape{n, 4, 4096} &&
           out.shape() == residual.shape() &&
           post.dtype() == DataType::kFloat32 && comb.dtype() == post.dtype() &&
           post.shape() == Tensor::Shape{n, 4} &&
           comb.shape() == Tensor::Shape{n, 4, 4} &&
           signals.dtype() == DataType::kInt32 &&
           signals.shape() == Tensor::Shape{kSignalWords};
  }

  void operator()(const Tensor x, const Tensor residual,
                  const Tensor post, const Tensor comb, Tensor signals,
                  const int64_t group_id, const int64_t rank,
                  Tensor out) const override {
    mhc_detail::CheckDisjoint(out, {x, residual, post, comb, signals});
    mhc_detail::CheckDisjoint(signals, {x, residual, post, comb});
    moore_reduce_post::Launch(x.data(), residual.data(), post.data(),
                              comb.data(), signals.data(), group_id, rank,
                              out.data(), x.size(0), stream_);
  }
};
}  // namespace infini::ops
