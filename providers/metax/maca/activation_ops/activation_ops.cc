#include "../mask_plan.h"
#include "../../../common/cuda_style/activation_ops/activation_ops.cuh"
#include "../../../common/cuda_style/activation_ops/axis_transform.cuh"
#include "../../../common/cuda_style/activation_ops/classify_clamp.cuh"

namespace infini::ops::cuda_style::classify_clamp {
namespace {
__global__ void is_inf_packs(const float *input, bool *out, unsigned count) {
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += blockDim.x * gridDim.x) {
    alignas(16) std::uint32_t bits[4];
    alignas(4) bool result[4];
    __builtin_memcpy(bits, __builtin_assume_aligned(input + 4 * i, 16), 16);
#pragma unroll
    for (unsigned j = 0; j < 4; ++j)
      result[j] = (bits[j] & 0x7fffffffu) == 0x7f800000u;
    __builtin_memcpy(__builtin_assume_aligned(out + 4 * i, 4), result, 4);
  }
}
} // namespace

template <>
class Plan<metax_training::MaskBackend, contracts::IsInf> final
    : public metax_training::MaskPlan<contracts::IsInf> {
public:
  void execute(const Context &ctx, const Args &a, const Attrs &attrs) override;
};

void Plan<metax_training::MaskBackend, contracts::IsInf>::execute(
    const Context &ctx, const Args &a, const Attrs &attrs) {
  metax_training::Backend::check_launch();
  const auto n = a.input.numel();
  if (n < 65536 || n > (std::uint64_t{1} << 32) || n % 4 ||
      reinterpret_cast<std::uintptr_t>(a.input.data()) % 16 ||
      reinterpret_cast<std::uintptr_t>(a.out.data()) % 4)
    return Plan<metax_training::Backend, contracts::IsInf>{}.execute(ctx, a, attrs);

  const auto count = static_cast<unsigned>(n / 4);
  const auto blocks = std::min(8192u, (count + 255) / 256);
  is_inf_packs<<<blocks, 256, 0, static_cast<mcStream_t>(ctx.stream)>>>(
      static_cast<const float *>(a.input.data()), static_cast<bool *>(const_cast<void *>(a.out.data())),
      count);
  metax_training::Backend::check_launch();
}
} // namespace infini::ops::cuda_style::classify_clamp

namespace {
struct metax_maca_activation_ops final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void metax_maca_activation_ops::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::activation_ops::install_all<metax_training::Backend>(registry, "metax.maca");
  cuda_style::axis_transform::install_all<metax_training::Backend>(registry, "metax.maca");
  cuda_style::classify_clamp::install_all<metax_training::MaskBackend>(registry, "metax.maca");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_activation_ops)
