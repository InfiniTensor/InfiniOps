#include <infini/ops/contracts/rotary_cache.h>

#include <common/maca_bfloat16.h>
#include <common/maca_fp16.h>
#include <mcr/mc_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace {
using namespace infini::ops;
using Contract = contracts::RotaryCache;
constexpr auto device = Device::Type::kMetax;

// The previous MetaX provider used the same FP32 frequency and trigonometry.
// One thread writes both halves so the sine and cosine share the same phase.
template <class T>
__global__ void write_cache(T *out, std::uint64_t count, std::uint32_t half_width, float base) {
  for (std::uint64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
       i += blockDim.x * gridDim.x) {
    const auto channel = i % half_width;
    const auto position = i / half_width;
    const float exponent = static_cast<float>(channel) / static_cast<float>(half_width);
    const float frequency = 1.0f / powf(base, exponent);
    const float phase = static_cast<float>(position) * frequency;
    const auto offset = position * (2 * half_width) + channel;
    out[offset] = static_cast<T>(cosf(phase));
    out[offset + half_width] = static_cast<T>(sinf(phase));
  }
}

template <class T>
void launch(const Tensor &out, float base, mcStream_t stream) {
  constexpr auto threads = 256u;
  const auto count = static_cast<std::uint64_t>(out.numel()) / 2;
  const auto blocks = static_cast<unsigned>(std::min<std::uint64_t>(65535, (count + threads - 1) / threads));
  write_cache<T><<<blocks, threads, 0, stream>>>(static_cast<T *>(const_cast<void *>(out.data())),
                                                count, out.size(1) / 2, base);
}

class RotaryCachePlan final : public sdk::Implementation<Contract> {
public:
  bool capture_safe() const override { return true; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    const auto stream = static_cast<mcStream_t>(context.stream);
    const auto base = static_cast<float>(attrs.base);
    switch (args.out.dtype()) {
    case DataType::kFloat16: launch<__half>(args.out, base, stream); break;
    case DataType::kBFloat16: launch<__maca_bfloat16>(args.out, base, stream); break;
    case DataType::kFloat32: launch<float>(args.out, base, stream); break;
    default: throw std::invalid_argument("MetaX RotaryCache output dtype is unsupported");
    }
    const auto status = mcPeekAtLastError();
    if (status != mcSuccess)
      throw std::runtime_error(mcGetErrorString(status));
  }
};

struct metax_maca_rotary_cache final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_rotary_cache::publish(sdk::Registry &registry) {
  registry.add<Contract>({"metax.maca.rotary_cache", Contract::hash,
    [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
      if (args.out.numel() > std::numeric_limits<std::uint32_t>::max())
        return Support::No("MetaX RotaryCache exceeds the kernel index range");
      int current = -1;
      if (mcGetDevice(&current) != mcSuccess || current != context.device.index())
        return Support::No("MetaX RotaryCache requires its owning device");
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &, const Contract::Attrs &) {
      return std::make_unique<RotaryCachePlan>();
    }, device});
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_rotary_cache)
