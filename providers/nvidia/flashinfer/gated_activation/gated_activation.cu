#include <infini/ops/contracts/gated_activation.h>
#include "../../cuda/common/active_stream.h"
#include "verified_gate.cuh"
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>
#include <limits>

namespace {
using namespace infini::ops;
using Gate = contracts::GatedActivation;
using BF = __nv_bfloat16;

// Preserve the native CUDA activation order, including the storage boundary
// before FlashInfer's FP32 multiply. This is a separate-input contract.
template<bool Gelu>
__device__ __forceinline__ float staged(const float &x) {
  float a;
  if constexpr (Gelu)
    a = 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
  else
    a = __fmul_rn(x, __frcp_rn(__fadd_rn(1.f, __expf(-x))));
  return float(__float2bfloat16_rn(a));
}

struct FlashGate final : sdk::Implementation<Gate> {
  // Contract validation already checks positive BF16 matrices, mode and aliases.
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (!nvidia::owns_stream(ctx))
      return Support::No("FlashInfer gate requires a stream on the current NVIDIA device");
    const auto rows = a.y.size(0), width = a.y.size(1);
    // Require overlapping input spans across rows. With a single row two
    // unrelated allocations could merely have adjacent addresses.
    if (rows < 2 || width % 8 || width > std::numeric_limits<int>::max() / 2 / rows)
      return Support::No("FlashInfer gate needs multiple rows of full vectors within signed indexing");
    const auto pitch = static_cast<std::int64_t>(2 * width);
    if (a.gate.stride(1) != 1 || a.up.stride(1) != 1 ||
        a.gate.stride(0) != pitch || a.up.stride(0) != pitch || !a.y.IsContiguous())
      return Support::No("FlashInfer gate needs packed input rows and dense output");
    const auto x = reinterpret_cast<std::uintptr_t>(a.gate.data());
    const auto u = reinterpret_cast<std::uintptr_t>(a.up.data());
    const auto y = reinterpret_cast<std::uintptr_t>(a.y.data());
    if (!x || !y || x % 16 || y % 16 || u <= x || u - x != width * sizeof(BF))
      return Support::No("FlashInfer gate needs aligned adjacent gate and up slices");
    return Support::Yes();
  }

  explicit FlashGate(const Args &a)
      : rows(a.y.size(0)), width(a.y.size(1)), threads(std::min(1024, width / 8)) {
    // Avoid reprocessing a partial vector block in the 0.6.12 scalar tail.
    while ((width / 8) % threads) --threads;
  }

  template<bool Gelu> void launch(const Args &a, cudaStream_t stream) const {
    flashinfer::activation::act_and_mul_kernel<BF, staged<Gelu>><<<rows, threads, 0, stream>>>(
        static_cast<BF *>(const_cast<void *>(a.y.data())),
        static_cast<const BF *>(a.gate.data()), width);
  }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    if (v.act) launch<true>(a, stream);
    else launch<false>(a, stream);
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }

  int rows, width, threads;
};

struct nvidia_flashinfer_gated_activation {
  static void publish(sdk::Registry &registry);
};

void nvidia_flashinfer_gated_activation::publish(sdk::Registry &registry) {
  registry.add_binding_limited_variant<Gate>({
      "nvidia.flashinfer.gated_activation", Gate::hash, FlashGate::supports,
      [](const Context &, const Gate::Args &a, const Gate::Attrs &) {
        return std::make_unique<FlashGate>(a);
      }, Device::Type::kNvidia});
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_flashinfer_gated_activation)
