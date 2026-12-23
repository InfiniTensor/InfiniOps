#include "../../common/direct_registration.h"

#include "../../../providers/nvidia/marlin/w4a16/submission.h"

namespace infini::ops {
namespace {
class NvidiaMarlinGemm final : public W4MarlinGemm {
 public:
  NvidiaMarlinGemm(Tensor a, Tensor b, Tensor scales, Tensor zeros, Tensor g_idx,
                   Tensor perm, Tensor bias, std::int64_t scheme, std::int64_t group,
                   bool full, float alpha, Tensor out)
      : W4MarlinGemm(a, b, scales, zeros, g_idx, perm, bias, scheme, group, full, alpha, out),
        submission_({a, b, scales, out, &zeros, &g_idx, &perm, &bias}, {scheme, group, full, alpha}) {}

  std::size_t workspace_size_in_bytes() const override { return submission_.workspace_size_in_bytes(); }

  void operator()(Tensor a, Tensor b, Tensor scales, Tensor zeros, Tensor g_idx,
                  Tensor perm, Tensor bias, std::int64_t scheme, std::int64_t group,
                  bool full, float alpha, Tensor out) const override {
    w4::require(scheme == scheme_ && group == group_ && full == full_ && alpha == alpha_,
                "W4 GEMM attributes changed");
    submission_.run(static_cast<cudaStream_t>(stream_), workspace_, workspace_size_in_bytes_,
                    {a, b, scales, out, &zeros, &g_idx, &perm, &bias});
  }
 private:
  nvidia_marlin::Gemm submission_;
};
} // namespace
} // namespace infini::ops

INFINIOPS_LEGACY_DIRECT(nvidia_w4_marlin_gemm_0, NvidiaMarlinGemm)
