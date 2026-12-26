#include <cuda_runtime.h>
#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/copy.h>

#include <cstdint>
#include <stdexcept>

extern "C" int hipStreamGetDevice(void *, int *);

namespace {
using namespace infini::ops;

// Materialize the zero-stride group axis directly from either [H,T,D]
// or [T,H,D] storage. Each lane reads eight BF16 bit patterns only once.
__global__ void repeat_heads(uint4 *__restrict__ dst, const uint4 *__restrict__ src,
                             unsigned tokens, unsigned head_step, unsigned token_step) {
  const unsigned h = blockIdx.y;
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned span = tokens * 16;
  if (i >= span) return;
  const auto value = src[h * head_step + (i / 16) * token_step + i % 16];
#pragma unroll
  for (unsigned g = 0; g < 4; ++g)
    dst[(h * 4 + g) * span + i] = value;
}

struct RepeatHeads final : sdk::Implementation<contracts::Copy>, sdk::source::BindingLimited {
  static constexpr auto provider_id() { return "hygon.dtk.copy.repeat_heads"; }

  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    const auto &x = a.input;
    const auto &y = a.out;
    if (x.dtype() != DataType::kBFloat16 || x.ndim() != 5 || x.shape() != y.shape() ||
        !y.IsContiguous() || x.size(0) != 1 || x.size(2) != 4 || x.size(4) != 128 ||
        x.stride(2) != 0 || x.stride(4) != 1)
      return Support::No("Expected expanded BF16 [1,H,4,T,128] and contiguous output");
    const auto h = x.size(1), t = x.size(3);
    if ((h != 4 && h != 8 && h != 16) || t < 256 || t > 2048 ||
        !((x.stride(1) == 128 && x.stride(3) == Tensor::Stride(h * 128)) ||
          (x.stride(1) == Tensor::Stride(t * 128) && x.stride(3) == 128)))
      return Support::No("Expected dense HTD or THD source in the qualified size range");
    if ((reinterpret_cast<std::uintptr_t>(x.data()) |
         reinterpret_cast<std::uintptr_t>(y.data())) % 16)
      return Support::No("RepeatHeads requires aligned packets on both bindings");
    int device = -1, owner = -1;
    if (ctx.device.type() != Device::Type::kHygon || !ctx.stream ||
        cudaGetDevice(&device) != cudaSuccess || device != ctx.device.index() ||
        hipStreamGetDevice(ctx.stream, &owner) != 0 || owner != device)
      return Support::No("RepeatHeads requires a stream on the active Hygon device");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    const auto check = [] {
      const auto status = cudaGetLastError();
      if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    };
    const auto &x = a.input;
    const unsigned tokens = x.size(3);
    const dim3 grid((tokens + 15) / 16, x.size(1));
    check();
    repeat_heads<<<grid, 256, 0, static_cast<cudaStream_t>(ctx.stream)>>>(
        static_cast<uint4 *>(const_cast<void *>(a.out.data())),
        static_cast<const uint4 *>(x.data()), tokens, x.stride(1) / 8, x.stride(3) / 8);
    check();
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(VARIANT, RepeatHeads)
