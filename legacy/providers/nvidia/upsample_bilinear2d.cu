#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/nvidia/cuda/resize_bilinear2d/submission.h"

namespace infini::ops {
namespace {
namespace native = nvidia_resize_bilinear2d;

class NvidiaBilinearResize final : public UpsampleBilinear2d {
public:
  static bool supports(Tensor input, const std::vector<std::int64_t> &output_size, bool,
                       std::optional<double> scales_h, std::optional<double> scales_w, Tensor out) {
    return output_size.size() == 2 &&
           native::supports(input, out, output_size[0], output_size[1], scales_h, scales_w);
  }

  NvidiaBilinearResize(Tensor input, const std::vector<std::int64_t> &output_size, bool align_corners,
                       std::optional<double> scales_h, std::optional<double> scales_w, Tensor out)
      : UpsampleBilinear2d(input, output_size, align_corners, scales_h, scales_w, out) {
    validate(input, output_size, scales_h, scales_w, out);
    layout_ = native::prepare_layout(input, out, align_corners);
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor input, std::vector<std::int64_t> output_size, bool align_corners,
                  std::optional<double> scales_h, std::optional<double> scales_w, Tensor out) const override {
    if (input.shape() != input_shape_ || input.strides() != input_strides_ || input.dtype() != input_type_ ||
        out.shape() != out_shape_ || out.strides() != out_strides_ || out.dtype() != out_type_ ||
        output_size != output_size_ || align_corners != align_corners_ || scales_h != scales_h_ ||
        scales_w != scales_w_ || out.device().index() != device_index_)
      throw std::invalid_argument("NVIDIA UpsampleBilinear2d metadata changed after Make");
    validate(input, output_size, scales_h, scales_w, out);
    native::Launch(input.data(), out.data(), input.dtype(), layout_, out.numel(),
                   static_cast<cudaStream_t>(stream_));
  }

private:
  static void validate(const Tensor &input, const std::vector<std::int64_t> &output_size,
                       std::optional<double> scales_h, std::optional<double> scales_w, const Tensor &out) {
    if (output_size.size() != 2 ||
        !native::supports(input, out, output_size[0], output_size[1], scales_h, scales_w, true))
      throw std::invalid_argument("unsupported NVIDIA UpsampleBilinear2d metadata, device or alias");
  }

  native::Layout layout_{};
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_upsample_bilinear2d_0(Registry &registry) {
  compat::add_overload<UpsampleBilinear2d, NvidiaBilinearResize, compat::UpsampleBilinear2dOverload0>(
      registry, "UpsampleBilinear2d", "lm.native.nvidia.upsample_bilinear2d.0",
      Device::Type::kNvidia, 0, compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
