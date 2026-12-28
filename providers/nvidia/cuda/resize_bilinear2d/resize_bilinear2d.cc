#include <infini/ops/detail/device_properties.h>
#include <infini/ops/contracts/resize_bilinear2d.h>

#include "submission.h"

#include <limits>

namespace infini::ops::nvidia_resize_bilinear2d {
namespace {
bool checked_contiguous(const Tensor &tensor) {
  std::size_t expected = 1;
  for (std::size_t i = 4; i > 0; --i) {
    const auto d = i - 1;
    if (tensor.size(d) == 1) continue;
    if (expected > static_cast<std::size_t>(std::numeric_limits<Tensor::Stride>::max()) ||
        tensor.stride(d) != static_cast<Tensor::Stride>(expected) ||
        expected > std::numeric_limits<std::size_t>::max() / tensor.size(d))
      return false;
    expected *= tensor.size(d);
  }
  return true;
}

bool overlaps(const void *a, std::size_t a_bytes, const void *b, std::size_t b_bytes) {
  const auto first = reinterpret_cast<std::uintptr_t>(a);
  const auto second = reinterpret_cast<std::uintptr_t>(b);
  const auto max = std::numeric_limits<std::uintptr_t>::max();
  return a_bytes > max - first || b_bytes > max - second ||
         (first < second + b_bytes && second < first + a_bytes);
}

float scale(std::size_t input, std::size_t output, bool align_corners) {
  if (!align_corners) return static_cast<float>(input) / static_cast<float>(output);
  if (output == 1) return 0.0F;
  return static_cast<float>(input - 1) / static_cast<float>(output - 1);
}
} // namespace

bool supports(const Tensor &input, const Tensor &out, std::int64_t height, std::int64_t width,
              std::optional<double> scales_h, std::optional<double> scales_w, bool invocation) {
  const auto dtype = input.dtype();
  if (input.device().type() != Device::Type::kNvidia || input.device() != out.device() ||
      input.ndim() != 4 || out.ndim() != 4 || input.strides().size() != 4 ||
      out.strides().size() != 4 || height <= 0 || width <= 0 || scales_h || scales_w ||
      dtype != out.dtype() || (dtype != DataType::kFloat16 && dtype != DataType::kBFloat16 &&
                              dtype != DataType::kFloat32) ||
      input.size(0) != out.size(0) || input.size(1) != out.size(1))
    return false;
  if (dtype == DataType::kBFloat16) {
    device_properties::Architecture<cudaDeviceProp> property{};
    if (!device_properties::read(property, input.device().index(), cudaGetDeviceProperties, cudaSuccess) || property.major < 8)
      return false;
  }
  constexpr auto spatial_limit = static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
  if (static_cast<std::uint64_t>(height) > spatial_limit || static_cast<std::uint64_t>(width) > spatial_limit ||
      out.size(2) != static_cast<std::size_t>(height) || out.size(3) != static_cast<std::size_t>(width) ||
      input.size(2) > spatial_limit || input.size(3) > spatial_limit)
    return false;

  constexpr auto max = std::numeric_limits<std::size_t>::max();
  constexpr auto extent_limit = static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max());
  std::size_t input_span = 1, output_count = 1;
  for (std::size_t d = 0; d < 4; ++d) {
    const auto extent = input.size(d);
    const auto stride = input.stride(d);
    if (!extent || !out.size(d) || stride < 0 ||
        static_cast<std::uint64_t>(stride) > std::numeric_limits<std::int64_t>::max() ||
        extent > extent_limit || out.size(d) > extent_limit ||
        extent - 1 > (max - input_span) / static_cast<std::size_t>(stride ? stride : 1) ||
        output_count > max / out.size(d))
      return false;
    input_span += (extent - 1) * static_cast<std::size_t>(stride);
    output_count *= out.size(d);
  }
  const auto storage_width = input.element_size();
  if (!storage_width || input_span > max / storage_width || output_count > max / storage_width ||
      !checked_contiguous(out))
    return false;
  if (!invocation) return true;
  int current = -1;
  if (cudaGetDevice(&current) != cudaSuccess || current != input.device().index() ||
      !input.data() || !out.data() || reinterpret_cast<std::uintptr_t>(input.data()) % storage_width ||
      reinterpret_cast<std::uintptr_t>(out.data()) % storage_width)
    return false;
  return !overlaps(input.data(), input_span * storage_width, out.data(), output_count * storage_width);
}

Layout prepare_layout(const Tensor &input, const Tensor &out, bool align_corners) {
  Layout p{input.size(1), input.size(2), input.size(3), out.size(2), out.size(3), {},
           scale(input.size(2), out.size(2), align_corners),
           scale(input.size(3), out.size(3), align_corners), align_corners};
  for (std::size_t d = 0; d < 4; ++d)
    p.input_strides[d] = static_cast<std::size_t>(input.stride(d));
  return p;
}
} // namespace infini::ops::nvidia_resize_bilinear2d

namespace {
using namespace infini::ops;
namespace native = nvidia_resize_bilinear2d;
using Contract = contracts::ResizeBilinear2d;
constexpr auto device = Device::Type::kNvidia;

class ResizePlan final : public sdk::Implementation<Contract> {
public:
  ResizePlan(const Contract::Args &a, const Contract::Attrs &attrs)
      : layout_(native::prepare_layout(a.input, a.out, attrs.align_corners)), count_(a.out.numel()) {}

  bool capture_safe() const override { return true; }

  void execute(const Context &context, const Contract::Args &a, const Contract::Attrs &) override {
    native::Launch(a.input.data(), const_cast<void *>(a.out.data()), a.input.dtype(),
                   layout_, count_, static_cast<cudaStream_t>(context.stream));
  }

private:
  native::Layout layout_;
  std::size_t count_;
};

struct nvidia_cuda_resize_bilinear2d final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_resize_bilinear2d::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_RESIZE_BILINEAR_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.upsample_bilinear2d.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.resize_bilinear2d";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &at) {
        int current = -1;
        if (cudaGetDevice(&current) != cudaSuccess || current != ctx.device.index())
          return Support::No("pinned spatial provider requires its owning NVIDIA device");
        return native::supports(a.input, a.out, static_cast<std::int64_t>(a.out.size(2)),
                                static_cast<std::int64_t>(a.out.size(3)), at.scales_h, at.scales_w)
            ? Support::Yes() : Support::No("unsupported NVIDIA bilinear resize metadata");
      },
      [](const Context &, const Contract::Args &a, const Contract::Attrs &attrs) {
        return std::make_unique<ResizePlan>(a, attrs);
      },
      device});
#ifdef INFINIOPS_NVIDIA_RESIZE_BILINEAR_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_resize_bilinear2d)
