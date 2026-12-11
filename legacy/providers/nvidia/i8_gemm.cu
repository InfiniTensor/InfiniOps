#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/nvidia/cublas/i8_gemm/submission.h"

namespace infini::ops {
namespace {
using Submission = nvidia_i8_gemm_detail::Submission;

class NvidiaI8Gemm final : public I8Gemm {
public:
  static bool supports(Tensor c, Tensor a, Tensor as, Tensor b, Tensor bs,
                       const std::optional<Tensor> &bias) {
    return Submission::supports(c, a, as, b, bs, bias);
  }

  NvidiaI8Gemm(Tensor c, Tensor a, Tensor as, Tensor b, Tensor bs, std::optional<Tensor> bias)
      : I8Gemm(c, a, as, b, bs, bias), submission_(c, a, as, b, bs, bias) {}

  std::size_t workspace_size_in_bytes() const override { return submission_.workspace_size(); }
  bool capture_safe() const override { return true; }

  void operator()(Tensor c, Tensor a, Tensor as, Tensor b, Tensor bs,
                  std::optional<Tensor> bias) const override {
    submission_.run(static_cast<cudaStream_t>(stream_), workspace_, workspace_size_in_bytes_,
                    c, a, as, b, bs, bias);
  }

private:
  Submission submission_;
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_i8_gemm_0(Registry &registry) {
  compat::add_overload<I8Gemm, NvidiaI8Gemm, compat::I8GemmOverload0>(
      registry, "I8Gemm", "lm.native.nvidia.i8_gemm.0", Device::Type::kNvidia, 0,
      compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
