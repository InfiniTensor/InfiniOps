#include "../../common/direct_registration.h"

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
} // namespace infini::ops

INFINIOPS_LEGACY_DIRECT(nvidia_i8_gemm_0, NvidiaI8Gemm)
