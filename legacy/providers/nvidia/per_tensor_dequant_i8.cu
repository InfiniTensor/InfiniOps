#include "../../common/direct_registration.h"

#include "../../../providers/nvidia/cuda/per_tensor_i8/submission.h"

namespace infini::ops {
namespace {
class NvidiaPerTensorDequantI8 final : public PerTensorDequantI8 {
public:
  static bool supports(Tensor x, Tensor packed, Tensor scale, const std::optional<Tensor> &zero) {
    return !zero && nvidia_per_tensor_i8_detail::supports(x, packed, scale, false);
  }

  NvidiaPerTensorDequantI8(Tensor x, Tensor packed, Tensor scale, std::optional<Tensor> zero)
      : PerTensorDequantI8(x, packed, scale, zero),
        submission_(require_symmetric(x, zero), packed, scale, false) {}

  bool capture_safe() const override { return true; }

  void operator()(Tensor x, Tensor packed, Tensor scale, std::optional<Tensor> zero) const override {
    if (zero)
      throw std::invalid_argument("unsupported per-tensor INT8 operands");
    submission_.dequantize(static_cast<cudaStream_t>(stream_), x, packed, scale);
  }

private:
  static const Tensor &require_symmetric(const Tensor &x, const std::optional<Tensor> &zero) {
    if (zero)
      throw std::invalid_argument("unsupported per-tensor INT8 operands");
    return x;
  }

  nvidia_per_tensor_i8_detail::Submission submission_;
};
} // namespace
} // namespace infini::ops

INFINIOPS_LEGACY_DIRECT(nvidia_per_tensor_dequant_i8_0, NvidiaPerTensorDequantI8)
