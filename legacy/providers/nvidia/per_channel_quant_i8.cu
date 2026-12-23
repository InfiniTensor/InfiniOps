#include "../../common/direct_registration.h"

#include "../../../providers/nvidia/cuda/per_channel_quant_i8/submission.h"

namespace infini::ops {
namespace {
class NvidiaPerChannelQuantI8 final : public PerChannelQuantI8 {
public:
  using PerChannelQuantI8::PerChannelQuantI8;

  static bool supports(Tensor x, Tensor packed, Tensor scale) {
    return nvidia_per_channel_i8_detail::supports(x, packed, scale);
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor x, Tensor packed, Tensor scale) const override {
    nvidia_per_channel_i8_detail::submit(static_cast<cudaStream_t>(stream_), x, packed, scale);
  }
};
} // namespace
} // namespace infini::ops

INFINIOPS_LEGACY_DIRECT(nvidia_per_channel_quant_i8_0, NvidiaPerChannelQuantI8)
