#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/nvidia/cuda/argmax/submission.h"

namespace infini::ops {
namespace {
constexpr auto device = Device::Type::kNvidia;

class NvidiaArgmax final : public Argmax {
public:
  static bool supports(const Tensor &input, std::optional<std::int64_t> dim,
                       bool keepdim, const Tensor &out) {
    return nvidia::ArgmaxSubmission::supports(input, dim, keepdim, out);
  }
  NvidiaArgmax(Tensor input, std::optional<std::int64_t> dim, bool keepdim, Tensor out)
      : Argmax(input, dim, keepdim, out), submission_(input, dim, keepdim, out) {
    submission_.validate_storage(input, out);
  }
  bool capture_safe() const override { return true; }
  std::size_t workspace_size_in_bytes() const override { return submission_.workspace_size_in_bytes(); }
  void operator()(Tensor input, std::optional<std::int64_t> dim, bool keepdim,
                  Tensor out) const override {
    if (input.shape() != input_shape_ || input.strides() != input_strides_ ||
        input.dtype() != input_type_ || out.shape() != out_shape_ ||
        out.strides() != out_strides_ || out.dtype() != out_type_ || dim != dim_ ||
        keepdim != keepdim_ || out.device().index() != device_index_)
      throw std::invalid_argument("NVIDIA Argmax call metadata changed after Make");
    if (input.device().type() != device || input.device() != out.device())
      throw std::invalid_argument("unsupported NVIDIA Argmax metadata, storage or current device");
    submission_.run(stream_, workspace_, workspace_size_in_bytes_, input, out);
  }

private:
  nvidia::ArgmaxSubmission submission_;
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_argmax_0(Registry &registry) {
  compat::add_overload<Argmax, NvidiaArgmax, compat::ArgmaxOverload0>(
      registry, "Argmax", "lm.native.nvidia.argmax.0", device, 0, compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
