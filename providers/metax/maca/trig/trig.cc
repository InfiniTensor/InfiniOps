#include <infini/ops/contracts/cos.h>
#include <infini/ops/contracts/sin.h>
#include "../stream_context.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kMetax;
constexpr unsigned threads = 256;

template<bool Cosine>
__global__ void trig(const float *input, float *out, std::size_t count) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += std::size_t(gridDim.x) * blockDim.x)
    out[i] = Cosine ? cosf(input[i]) : sinf(input[i]);
}

template<class Contract, bool Cosine>
class Plan final : public sdk::Implementation<Contract> {
public:
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const typename Contract::Args &args,
               const typename Contract::Attrs &) override {
    const auto count = args.out.numel();
    if (!count) return;
    const auto grid = unsigned(std::min<std::size_t>(1 + (count - 1) / threads, 65535));
    trig<Cosine><<<grid, threads, 0, static_cast<mcStream_t>(ctx.stream)>>>(
        static_cast<const float *>(args.input.data()),
        static_cast<float *>(const_cast<void *>(args.out.data())), count);
    const auto error = mcPeekAtLastError();
    if (error != mcSuccess) throw std::runtime_error(mcGetErrorString(error));
  }
};

template<class Contract, bool Cosine>
void add(sdk::Registry &registry, const char *name) {
  const auto id = std::string(name) + ":" + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &ctx, const typename Contract::Args &args, const typename Contract::Attrs &) {
      // The unary contract checks shapes and disjoint storage at execution.
      if (!metax::owns_stream(ctx) || args.input.device() != ctx.device ||
          args.out.device() != ctx.device || args.input.dtype() != DataType::kFloat32 ||
          args.out.dtype() != DataType::kFloat32 || !args.input.IsContiguous() ||
          !args.out.IsContiguous() || reinterpret_cast<std::uintptr_t>(args.input.data()) % alignof(float) ||
          reinterpret_cast<std::uintptr_t>(args.out.data()) % alignof(float) ||
          args.input.numel() > std::numeric_limits<std::ptrdiff_t>::max() / sizeof(float))
        return Support::No("MetaX trig requires aligned contiguous FP32 tensors on an owning stream");
      return Support::Yes();
    },
    [](const Context &, const typename Contract::Args &, const typename Contract::Attrs &) {
      return std::make_unique<Plan<Contract, Cosine>>();
    }, device});
  registry.set_default<Contract>(device, id);
}

struct metax_maca_trig final {
  static void publish(sdk::Registry &r);
};

void metax_maca_trig::publish(sdk::Registry &r) {
  add<contracts::Cos, true>(r, "metax.maca.cos");
  add<contracts::Sin, false>(r, "metax.maca.sin");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_trig)
