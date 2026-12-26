#include "../training_backend.h"
#include "../../../common/cuda_style/activation_ops/activation_ops.cuh"
#include "../../../common/cuda_style/activation_ops/axis_transform.cuh"
#include "../../../common/cuda_style/activation_ops/classify_clamp.cuh"

namespace infini::ops::cuda_style::classify_clamp {
namespace {
__global__ void is_inf_four(const float *input, bool *out, unsigned packs) {
  static_assert(sizeof(bool) == 1);
  for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < packs;
       i += gridDim.x * blockDim.x) {
    alignas(16) std::uint32_t words[4];
    alignas(4) bool flags[4];
    __builtin_memcpy(words, __builtin_assume_aligned(input + 4 * i, 16), sizeof(words));
#pragma unroll
    for (unsigned lane = 0; lane < 4; ++lane)
      flags[lane] = (words[lane] & 0x7fffffffu) == 0x7f800000u;
    __builtin_memcpy(__builtin_assume_aligned(out + 4 * i, 4), flags, sizeof(flags));
  }
}
} // namespace

template <>
void Plan<hygon_training::Backend, contracts::IsInf>::execute(
    const Context &ctx, const contracts::IsInf::Args &a, const contracts::IsInf::Attrs &) {
  const std::uint64_t n = a.input.numel();
  if (!n) return;
  auto stream = static_cast<cudaStream_t>(ctx.stream);
  auto input = static_cast<const float *>(a.input.data());
  auto out = static_cast<bool *>(const_cast<void *>(a.out.data()));
  // A prepared plan may be rebound to views with different offsets on every run.
  // Limit the packed path to whole vectors with 32-bit element offsets.
  if (n >= (1u << 20) && n <= (std::uint64_t{1} << 32) && n % 4 == 0 &&
      reinterpret_cast<std::uintptr_t>(input) % 16 == 0 &&
      reinterpret_cast<std::uintptr_t>(out) % 4 == 0) {
    const auto packs = static_cast<unsigned>(n / 4);
    is_inf_four<<<std::min(65535u, (packs + 255) / 256), 256, 0, stream>>>(input, out, packs);
  } else {
    const auto blocks = static_cast<unsigned>(std::min<std::uint64_t>(65535, 1 + (n - 1) / 256));
    apply<contracts::IsInf><<<blocks, 256, 0, stream>>>(input, out, n, 0, 0);
  }
  hygon_training::Backend::check_launch();
}
} // namespace infini::ops::cuda_style::classify_clamp

namespace {
struct hygon_dtk_activation_ops final {
  static void publish(infini::ops::sdk::Registry &registry);
};

void hygon_dtk_activation_ops::publish(infini::ops::sdk::Registry &registry) {
  using namespace infini::ops;
  cuda_style::activation_ops::install_all<hygon_training::Backend>(registry, "hygon.dtk");
  cuda_style::axis_transform::install_all<hygon_training::Backend>(registry, "hygon.dtk");
  cuda_style::classify_clamp::install_all<hygon_training::Backend>(registry, "hygon.dtk");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_activation_ops)
