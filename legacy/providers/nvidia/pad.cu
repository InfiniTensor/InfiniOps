#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/nvidia/cuda/pad/submission.h"

#include <cstring>
#include <functional>

namespace infini::ops {
namespace {
class NvidiaPad final : public Pad {
public:
  static bool supports(Tensor input, const std::vector<std::int64_t> &padding, const std::string &mode,
                       std::optional<double>, Tensor out) {
    return mode == "constant" && nvidia_pad_detail::Submission::supports(input, padding, out);
  }

  NvidiaPad(Tensor input, const std::vector<std::int64_t> &padding, const std::string &mode,
            std::optional<double> value, Tensor out)
      : Pad(input, padding, mode, value, out),
        submission_(input, checked_padding(mode, padding), value_, out) {}

  bool capture_safe() const override { return true; }

  void operator()(Tensor input, std::vector<std::int64_t> padding, std::string mode,
                  std::optional<double> value, Tensor out) const override {
    const auto fill = value.value_or(0.0);
    const std::equal_to<Tensor> same;
    if (!same(input, input_meta_) || !same(out, out_meta_) || padding != padding_ ||
        mode != mode_ || std::memcmp(&fill, &value_, sizeof(fill)))
      throw std::invalid_argument("NVIDIA Pad metadata or alias changed after Make");
    submission_.run(static_cast<cudaStream_t>(stream_), input, out);
  }

private:
  static const std::vector<std::int64_t> &checked_padding(
      const std::string &mode, const std::vector<std::int64_t> &padding) {
    if (mode != "constant")
      throw std::invalid_argument("unsupported NVIDIA Pad metadata, mode, device or alias");
    return padding;
  }

  nvidia_pad_detail::Submission submission_;
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_pad_0(Registry &registry) {
  compat::add_overload<Pad, NvidiaPad, compat::PadOverload0>(
      registry, "Pad", "lm.native.nvidia.pad.0", Device::Type::kNvidia, 0,
      compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
