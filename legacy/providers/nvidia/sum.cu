#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/nvidia/cuda/sum/submission.h"

namespace infini::ops {
namespace {
class NvidiaSum final : public Sum {
public:
  static bool supports(Tensor input, const std::optional<std::vector<std::int64_t>> &dim,
                       bool keepdim, std::optional<DataType> dtype, Tensor out) {
    return nvidia_sum::Submission::supports(input, dim, keepdim, dtype, out, false);
  }

  NvidiaSum(Tensor input, std::optional<std::vector<std::int64_t>> dim,
            bool keepdim, std::optional<DataType> dtype, Tensor out)
      : Sum(input, dim, keepdim, dtype, out), submission_(input, dim, keepdim, dtype, out) {}

  bool capture_safe() const override { return true; }

  void operator()(Tensor input, std::optional<std::vector<std::int64_t>> dim,
                  bool keepdim, std::optional<DataType> dtype, Tensor out) const override {
    if (input.shape() != input_shape_ || input.strides() != input_strides_ ||
        input.dtype() != input_type_ || out.shape() != out_shape_ ||
        out.strides() != out_strides_ || out.dtype() != out_type_ ||
        dim != dim_ || keepdim != keepdim_ || dtype != dtype_ ||
        out.device().index() != device_index_)
      throw std::invalid_argument("NVIDIA Sum metadata changed after Make");
    nvidia_sum::Submission::validate(input, dim, keepdim, dtype, out);
    submission_.run(static_cast<cudaStream_t>(stream_), input, out);
  }

private:
  nvidia_sum::Submission submission_;
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_sum_0(Registry &registry) {
  compat::add_overload<Sum, NvidiaSum, compat::SumOverload0>(
      registry, "Sum", "lm.native.nvidia.sum.0", Device::Type::kNvidia, 0,
      compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
