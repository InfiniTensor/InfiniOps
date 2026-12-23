#include "../../common/direct_registration.h"

#include "../../../providers/nvidia/cuda/fused_gated_delta_net_gating/submission.h"

#include <cstring>
#include <functional>

namespace infini::ops {
namespace {
class NvidiaDeltaGating final : public FusedGatedDeltaNetGating {
public:
  NvidiaDeltaGating(Tensor a_log, Tensor a, Tensor b, Tensor dt_bias, float beta, float threshold,
                   Tensor g, Tensor beta_output)
      : FusedGatedDeltaNetGating(a_log, a, b, dt_bias, beta, threshold, g, beta_output) {
    if (device_.type() != Device::Type::kNvidia)
      throw std::invalid_argument("gating requires NVIDIA device");
    nvidia_delta_gating::check_device(device_.index());
    if (!nvidia_delta_gating::supports_grid(total_))
      throw std::overflow_error("gating grid exceeds CUDA limit");
    layout_ = nvidia_delta_gating::make_layout(metadata_, beta, threshold);
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor a_log, Tensor a, Tensor b, Tensor dt_bias, float beta, float threshold,
                  Tensor g, Tensor beta_output) const override {
    nvidia_delta_gating::check_device(device_.index());
    const std::array<Tensor, 6> tensors{a_log, a, b, dt_bias, g, beta_output};
    for (std::size_t i = 0; i < tensors.size(); ++i)
      if (!std::equal_to<Tensor>{}(tensors[i], metadata_[i]))
        throw std::invalid_argument("gating metadata changed after Make");
    if (std::memcmp(&beta, &beta_, sizeof(float)) ||
        std::memcmp(&threshold, &threshold_, sizeof(float)))
      throw std::invalid_argument("gating attributes changed after Make");
    nvidia_delta_gating::submit(static_cast<cudaStream_t>(stream_), metadata_[1].dtype(), layout_,
        a_log.data(), a.data(), b.data(), dt_bias.data(),
        static_cast<float *>(g.data()), static_cast<float *>(beta_output.data()));
  }

private:
  nvidia_delta_gating::Layout layout_{};
};
} // namespace
} // namespace infini::ops

INFINIOPS_LEGACY_DIRECT(nvidia_fused_gated_delta_net_gating_0, NvidiaDeltaGating)
