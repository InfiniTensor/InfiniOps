#ifndef INFINI_OPS_LINKED_TVM_FFI_MOORE_MHC_PRE_MATE_H_
#define INFINI_OPS_LINKED_TVM_FFI_MOORE_MHC_PRE_MATE_H_

#include <memory>
#include <mutex>

#include "base/mhc_pre.h"

namespace infini::ops {

template <>
class Operator<MhcPre, Device::Type::kMoore, 16> : public MhcPre {
 public:
  bool capture_safe() const override { return true; }

  Operator(const Tensor input, const Tensor fn, const Tensor scale,
           const Tensor base, const double norm_eps, const double hc_eps,
           const int64_t sinkhorn_iters, Tensor out, Tensor post, Tensor comb);

  Operator(const Tensor input, const Tensor fn, const Tensor scale,
           const Tensor base, const Tensor layer_norm_weight,
           const double norm_eps, const double hc_eps,
           const int64_t sinkhorn_iters, const float layer_norm_eps, Tensor out,
           Tensor post, Tensor comb);

  Operator(const Tensor input, const Tensor fn, const Tensor scale,
           const Tensor base, const Tensor layer_norm_weight,
           const double norm_eps, const double hc_eps,
           const int64_t sinkhorn_iters, const float layer_norm_eps, Tensor out,
           Tensor post, Tensor comb, Tensor packed, Tensor packed_scales);

  void operator()(const Tensor input, const Tensor fn, const Tensor scale,
                  const Tensor base, const Tensor layer_norm_weight,
                  const double norm_eps, const double hc_eps,
                  const int64_t sinkhorn_iters, const float layer_norm_eps,
                  Tensor out, Tensor post, Tensor comb, Tensor packed,
                  Tensor packed_scales) const override;

  ~Operator() override;

  std::size_t workspace_size_in_bytes() const override;

  void operator()(const Tensor input, const Tensor fn, const Tensor scale,
                  const Tensor base, const double norm_eps, const double hc_eps,
                  const int64_t sinkhorn_iters, Tensor out, Tensor post,
                  Tensor comb) const override;

  void operator()(const Tensor input, const Tensor fn, const Tensor scale,
                  const Tensor base, const Tensor layer_norm_weight,
                  const double norm_eps, const double hc_eps,
                  const int64_t sinkhorn_iters, const float layer_norm_eps,
                  Tensor out, Tensor post, Tensor comb) const override;

 private:
  void Run(const Tensor input, const Tensor fn, const Tensor scale,
           const Tensor base, const double norm_eps, const double hc_eps,
           int64_t sinkhorn_iters,
           const std::optional<Tensor> layer_norm_weight, float layer_norm_eps,
           Tensor out, Tensor post, Tensor comb, uint8_t* packed = nullptr,
           float* packed_scales = nullptr) const;

  struct MateState;

  mutable std::unique_ptr<MateState> state_;

  mutable std::mutex mutex_;
};

}  // namespace infini::ops
#endif
