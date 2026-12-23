#include "../../common/direct_registration.h"

#include "../../../providers/nvidia/marlin/w4a16/submission.h"

namespace infini::ops {
namespace {
class NvidiaMarlinRepack final : public W4MarlinRepack {
 public:
  NvidiaMarlinRepack(Tensor qweight, Tensor perm, std::int64_t scheme, std::int64_t k,
                     std::int64_t n, Tensor out)
      : W4MarlinRepack(qweight, perm, scheme, k, n, out),
        submission_(qweight, &perm, {scheme, k, n}) {}

  void operator()(Tensor qweight, Tensor perm, std::int64_t scheme, std::int64_t k,
                  std::int64_t n, Tensor out) const override {
    w4::require(scheme == scheme_ && k == k_ && n == n_, "W4 repack attributes changed");
    submission_.run(static_cast<cudaStream_t>(stream_), qweight, &perm, out);
  }
 private:
  nvidia_marlin::Repack submission_;
};
} // namespace
} // namespace infini::ops

INFINIOPS_LEGACY_DIRECT(nvidia_w4_marlin_repack_0, NvidiaMarlinRepack)
