#ifndef INFINI_OPS_BASE_MUSA_FUSED_ALLREDUCE_RESIDUAL_RMS_NORM_NO_RAW_H_
#define INFINI_OPS_BASE_MUSA_FUSED_ALLREDUCE_RESIDUAL_RMS_NORM_NO_RAW_H_
#include <memory>

#include "operator.h"

namespace infini::ops {
namespace peer_rms {
constexpr size_t kSignalWords = 3 * 32 * 8;
struct Group {
  int64_t id;
  int rank;
  Tensor signals;
};
// Registration owns the handle only. The caller retains zero-initialized
// signals and orders graph launches until all peers have finished.
std::shared_ptr<const int64_t> Register(int64_t group, int rank,
                                        Tensor signals);
Group Lookup(int64_t comm_id, Device device);
}  // namespace peer_rms

class MusaFusedAllreduceResidualRmsNormNoRaw
    : public Operator<MusaFusedAllreduceResidualRmsNormNoRaw> {
 public:
  MusaFusedAllreduceResidualRmsNormNoRaw(const Tensor input,
                                         const Tensor residual,
                                         const Tensor weight, const float eps,
                                         const int64_t comm_id, Tensor output,
                                         Tensor residual_output) {}
  virtual void operator()(const Tensor input, const Tensor residual,
                          const Tensor weight, const float eps,
                          const int64_t comm_id, Tensor output,
                          Tensor residual_output) const = 0;
};
}  // namespace infini::ops
#endif
