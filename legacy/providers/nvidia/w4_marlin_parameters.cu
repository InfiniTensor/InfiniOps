#include "../../common/direct_registration.h"

#include "../../../providers/nvidia/marlin/w4a16/submission.h"

namespace infini::ops {
namespace {
class NvidiaMarlinParameters final : public W4MarlinParameters {
 public:
  NvidiaMarlinParameters(Tensor scales, Tensor qzeros, std::int64_t scheme,
                         std::int64_t k, std::int64_t n, std::int64_t group,
                         Tensor scales_out, Tensor zeros_out)
      : W4MarlinParameters(scales, qzeros, scheme, k, n, group, scales_out, zeros_out),
        submission_(scales, {scheme, k, n, group}) {}

  void operator()(Tensor scales, Tensor qzeros, std::int64_t scheme, std::int64_t k,
                  std::int64_t n, std::int64_t group, Tensor scales_out, Tensor zeros_out) const override {
    w4::require(scheme == scheme_ && k == k_ && n == n_ && group == group_,
                "W4 parameter attributes changed");
    submission_.run(static_cast<cudaStream_t>(stream_), scales, &qzeros, scales_out, &zeros_out);
  }
 private:
  nvidia_marlin::Parameters submission_;
};
} // namespace
} // namespace infini::ops

INFINIOPS_LEGACY_DIRECT(nvidia_w4_marlin_parameters_0, NvidiaMarlinParameters)
