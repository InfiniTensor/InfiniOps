#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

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

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_w4_marlin_parameters_0(Registry &registry) {
  compat::add_overload<W4MarlinParameters, NvidiaMarlinParameters, compat::W4MarlinParametersOverload0>(
      registry, "W4MarlinParameters", "lm.native.nvidia.w4_marlin_parameters.0", Device::Type::kNvidia, 0,
      compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
