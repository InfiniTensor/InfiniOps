#include <infini/ops/contracts/cast_accumulate.h>
#include "../common/primary_handle.h"
#include "../stream_context.h"
#include <common/maca_fp16.h>
#include <common/maca_bfloat16.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace infini::ops::cuda_style {

template <class Runtime, class T>
__global__ void accumulate_cast(const T* src, float* dst, std::size_t count) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += std::size_t(gridDim.x) * blockDim.x)
    dst[i] += Runtime::convert(src[i]);
}

// Four aligned BF16 inputs and four FP32 accumulators per thread. The
// caller bounds the element count, so even the rounded-up grid fits unsigned.
template <class Runtime>
__global__ void accumulate_bfloat4(const typename Runtime::BFloat *__restrict__ src,
                                   float *__restrict__ dst, unsigned count) {
  const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned offset = 4 * id;
  if (offset + 4 <= count) {
    alignas(8) typename Runtime::BFloat x[4];
    alignas(16) float y[4];
    __builtin_memcpy(x, __builtin_assume_aligned(src + offset, 8), sizeof(x));
    __builtin_memcpy(y, __builtin_assume_aligned(dst + offset, 16), sizeof(y));
#pragma unroll
    for (unsigned i = 0; i < 4; ++i)
      y[i] += Runtime::convert(x[i]);
    __builtin_memcpy(__builtin_assume_aligned(dst + offset, 16), y, sizeof(y));
  } else if (offset < count) {
    for (unsigned i = offset; i < count; ++i)
      dst[i] += Runtime::convert(src[i]);
  }
}

template <class Runtime>
class CastAccumulatePlan final : public sdk::Implementation<contracts::CastAccumulate> {
  using C = contracts::CastAccumulate;
  const metax::ContextIdentity owner_ = metax::current_context();

 public:
  CastAccumulatePlan() {
    if (!owner_.context)
      throw std::runtime_error("CastAccumulate could not identify the active context");
  }

  Support binding_support(const Context &) const override {
    return metax::current_context() == owner_
               ? Support::Yes()
               : Support::No("CastAccumulate requires the preparation context");
  }

  static Support supports(const Context& ctx, const C::Args& a, bool output_supported) {
    if (!output_supported || a.input.device() != ctx.device || !a.input.IsContiguous())
      return Support::No("CastAccumulate requires contiguous storage on the active device");
    return Support::Yes();
  }
  void execute(const Context& ctx, const C::Args& a, const C::Attrs&) override {
    const auto count = a.out.numel();
    if (!count) return;
    const auto blocks = static_cast<unsigned>(std::min<std::size_t>(65535, 1 + (count - 1) / 256));
    const auto stream = static_cast<typename Runtime::Stream>(ctx.stream);
    auto* dst = static_cast<float*>(const_cast<void*>(a.out.data()));
    Runtime::check_launch();
    // On C500 the original grid-stride kernel approaches streaming bandwidth
    // for large shards. Check both addresses again after every Plan rebind.
    if (a.input.dtype() == DataType::kBFloat16 && count >= (2u << 20) &&
        count <= (24u << 20) && reinterpret_cast<std::uintptr_t>(a.input.data()) % 8 == 0 &&
        reinterpret_cast<std::uintptr_t>(dst) % 16 == 0) {
      const unsigned grid = (static_cast<unsigned>(count) + 1023) / 1024;
      accumulate_bfloat4<Runtime><<<grid, 256, 0, stream>>>(
          static_cast<const typename Runtime::BFloat *>(a.input.data()), dst, static_cast<unsigned>(count));
    } else if (a.input.dtype() == DataType::kBFloat16)
      accumulate_cast<Runtime, typename Runtime::BFloat><<<blocks, 256, 0, stream>>>(
          static_cast<const typename Runtime::BFloat*>(a.input.data()), dst, count);
    else
      accumulate_cast<Runtime, typename Runtime::Half><<<blocks, 256, 0, stream>>>(
          static_cast<const typename Runtime::Half*>(a.input.data()), dst, count);
    Runtime::check_launch();
  }
};

} // namespace infini::ops::cuda_style

namespace {
using namespace infini::ops;
using Contract = contracts::CastAccumulate;
constexpr auto device = Device::Type::kMetax;

struct AccumulatorRuntime {
  using Stream = mcStream_t;
  using BFloat = __maca_bfloat16;
  using Half = __half;
  static __device__ float convert(BFloat x) { return static_cast<float>(x); }
  static __device__ float convert(Half x) { return static_cast<float>(x); }
  static void check_launch() {
    auto status = mcPeekAtLastError();
    if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status));
  }
};
using Accumulator = cuda_style::CastAccumulatePlan<AccumulatorRuntime>;

Support eligible(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) {
  if (!metax::owns_stream(ctx)) {
    return Support::No("CastAccumulate requires an active stream on the current device");
  }
  const auto &out = args.out;
  const bool output_supported = out.device() == ctx.device && out.dtype() == DataType::kFloat32 &&
                                out.IsContiguous();
  return Accumulator::supports(ctx, args, output_supported);
}

struct metax_maca_cast_accumulate final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_cast_accumulate::publish(sdk::Registry &registry) {
  const auto id = std::string("metax.maca.cast_accumulate:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, eligible,
                          [](const Context &, const Contract::Args &, const Contract::Attrs &) {
                            return std::make_unique<Accumulator>();
                          }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_cast_accumulate)
