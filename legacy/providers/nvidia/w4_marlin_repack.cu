#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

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

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_w4_marlin_repack_0(Registry &registry) {
  compat::add_overload<W4MarlinRepack, NvidiaMarlinRepack, compat::W4MarlinRepackOverload0>(
      registry, "W4MarlinRepack", "lm.native.nvidia.w4_marlin_repack.0", Device::Type::kNvidia, 0,
      compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
