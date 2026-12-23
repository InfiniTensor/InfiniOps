#include "../../common/direct_registration.h"

#include "../../../providers/nvidia/cuda/layer_norm/submission.h"

#include <cstring>
#include <functional>

namespace infini::ops {
namespace {
class NvidiaLayerNorm final : public LayerNorm {
public:
  static bool supports(Tensor input, Tensor weight, const std::optional<Tensor> &bias,
                       float, Tensor out) {
    return nvidia_layer_norm::Submission::supports(input, weight, bias, out);
  }

  NvidiaLayerNorm(Tensor input, Tensor weight, std::optional<Tensor> bias, float eps, Tensor out)
      : LayerNorm(input, weight, bias, eps, out),
        submission_(input, weight, bias, eps, out) {}

  bool capture_safe() const override { return true; }

  void operator()(Tensor input, Tensor weight, std::optional<Tensor> bias,
                  float eps, Tensor out) const override {
    const std::equal_to<Tensor> same;
    if (!same(input, input_meta_) || !same(weight, weight_meta_) ||
        !same(out, out_meta_) || bias.has_value() != bias_meta_.has_value() ||
        (bias && !same(*bias, *bias_meta_)) || std::memcmp(&eps, &eps_, sizeof(eps)))
      throw std::invalid_argument("NVIDIA LayerNorm call metadata or alias changed after Make");
    submission_.run(static_cast<cudaStream_t>(stream_), input, weight, bias, out);
  }

private:
  nvidia_layer_norm::Submission submission_;
};
} // namespace
} // namespace infini::ops

INFINIOPS_LEGACY_DIRECT(nvidia_layer_norm_0, NvidiaLayerNorm)
