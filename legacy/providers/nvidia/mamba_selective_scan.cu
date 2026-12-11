#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/nvidia/cuda/mamba_selective_scan/submission.h"

#include <cstring>

namespace infini::ops {
namespace {
class NvidiaMambaScan final : public MambaSelectiveScan {
public:
  static bool supports(Tensor out, Tensor x, Tensor dt, Tensor b, Tensor c, Tensor a_log,
                       Tensor d, Tensor gate, Tensor dt_bias, Tensor state) {
    try {
      ValidateMetadata({out, x, dt, b, c, a_log, d, gate, dt_bias, state});
      return true;
    } catch (const std::invalid_argument &) {
      return false;
    } catch (const std::overflow_error &) {
      return false;
    }
  }

  NvidiaMambaScan(Tensor out, Tensor x, Tensor dt, Tensor b, Tensor c, Tensor a_log,
                   Tensor d, Tensor gate, Tensor dt_bias, Tensor state)
      : MambaSelectiveScan(out, x, dt, b, c, a_log, d, gate, dt_bias, state),
        submission_layout_{layout_.batch, layout_.length, layout_.channels, layout_.states, {}, layout_.contiguous},
        prepared_{out, x, dt, b, c, a_log, d, gate, dt_bias, state} {
    std::memcpy(submission_layout_.strides, layout_.strides, sizeof(submission_layout_.strides));
  }

  void operator()(Tensor out, Tensor x, Tensor dt, Tensor b, Tensor c, Tensor a_log,
                  Tensor d, Tensor gate, Tensor dt_bias, Tensor state) const override {
    const std::array<Tensor, 10> tensors{out, x, dt, b, c, a_log, d, gate, dt_bias, state};
    nvidia_mamba::Buffers buffers{};
    for (std::size_t i = 0; i < tensors.size(); ++i) {
      const auto &t = tensors[i];
      const auto &cached = prepared_[i];
      if (t.shape() != cached.shape() || t.strides() != cached.strides() ||
          t.dtype() != cached.dtype() || t.device() != cached.device() || (t.numel() && !t.data()))
        throw std::invalid_argument("MambaSelectiveScan metadata changed or nonempty storage is null");
      buffers[i] = t.data();
    }
    nvidia_mamba::submit(static_cast<cudaStream_t>(stream_), dtype_, a_log.dtype(), submission_layout_, buffers);
  }

private:
  nvidia_mamba::MambaScanLayout submission_layout_;
  std::array<Tensor, 10> prepared_;
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_mamba_selective_scan_0(Registry &registry) {
  compat::add_overload<MambaSelectiveScan, NvidiaMambaScan, compat::MambaSelectiveScanOverload0>(
      registry, "MambaSelectiveScan", "lm.native.nvidia.mamba_selective_scan.0",
      Device::Type::kNvidia, 0, compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
