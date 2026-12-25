#include <infini/ops/contracts/cast_accumulate.h>
#include <mcr/mc_runtime.h>
#include <common/maca_fp16.h>
#include <common/maca_bfloat16.h>

#include <algorithm>
#include <cstddef>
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

// The contract checks overlap, shape and natural alignment on each binding.
// The caller qualifies its stream and destination using the existing device guard.
template <class Runtime>
class CastAccumulatePlan final : public sdk::Implementation<contracts::CastAccumulate> {
  using C = contracts::CastAccumulate;
 public:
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
    if (a.input.dtype() == DataType::kBFloat16)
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
  int current = -1;
  if (!ctx.stream || ctx.device.type() != device || mcGetDevice(&current) != mcSuccess ||
      current != ctx.device.index()) {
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
