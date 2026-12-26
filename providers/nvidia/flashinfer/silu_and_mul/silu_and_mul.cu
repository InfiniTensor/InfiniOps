#include <infini/ops/contracts/silu_and_mul.h>
#include "../../cuda/common/active_stream.h"
#include "flashinfer_silu.cuh"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace {
using namespace infini::ops;
using Op = contracts::SiluAndMul;
constexpr auto device = Device::Type::kNvidia;
constexpr unsigned lanes = 16 / sizeof(__half);

struct FlashInferSilu final : sdk::Implementation<Op> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (a.input.device() != ctx.device || a.out.device() != ctx.device || !nvidia::owns_stream(ctx))
      return Support::No("FlashInfer SiLU needs an explicit stream on the current NVIDIA device");
    if (a.out.dtype() != DataType::kFloat16 && a.out.dtype() != DataType::kBFloat16)
      return Support::No("FlashInfer SiLU supports FP16 and BF16");
    if (!a.out.numel()) return Support::Yes();
    if (!a.input.IsContiguous() || !a.out.IsContiguous())
      return Support::No("FlashInfer SiLU needs packed contiguous rows");
    const auto width = a.out.size(-1);
    if (width % lanes || width > std::numeric_limits<int>::max() ||
        a.out.numel() / width > std::numeric_limits<int>::max())
      return Support::No("FlashInfer SiLU needs full vectors and signed 32-bit width and grid");
    if (reinterpret_cast<std::uintptr_t>(a.input.data()) % 16 ||
        reinterpret_cast<std::uintptr_t>(a.out.data()) % 16)
      return Support::No("FlashInfer SiLU needs 16-byte aligned bindings");
    return Support::Yes();
  }

  explicit FlashInferSilu(const Args &a) {
    if (!a.out.numel()) return;
    width = static_cast<int>(a.out.size(-1));
    rows = static_cast<unsigned>(a.out.numel() / width);
    const auto vectors = width / lanes;
    // In 0.6.12 the scalar remainder starts at the last full block.
    // Divide the row exactly so it cannot revisit vector stores.
    threads = std::min(vectors, 1024u);
    while (vectors % threads) --threads;
  }

  template <class T> void launch(const Args &a, cudaStream_t stream) const {
    flashinfer::activation::act_and_mul_kernel<T, silu><<<rows, threads, 0, stream>>>(
        static_cast<T *>(const_cast<void *>(a.out.data())),
        static_cast<const T *>(a.input.data()), width);
  }

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!rows) return;
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    if (a.out.dtype() == DataType::kFloat16) launch<__half>(a, stream);
    else launch<__nv_bfloat16>(a, stream);
    const auto result = cudaPeekAtLastError();
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
  }

  unsigned rows = 0, threads = 0;
  int width = 0;
};

struct nvidia_flashinfer_silu_and_mul {
  static void publish(sdk::Registry &registry);
};

void nvidia_flashinfer_silu_and_mul::publish(sdk::Registry &registry) {
  registry.add_binding_limited_variant<Op>({"nvidia.flashinfer.silu_and_mul", Op::hash, FlashInferSilu::supports,
      [](const Context &, const Op::Args &a, const Op::Attrs &) {
        return std::make_unique<FlashInferSilu>(a);
      }, device});
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_flashinfer_silu_and_mul)
