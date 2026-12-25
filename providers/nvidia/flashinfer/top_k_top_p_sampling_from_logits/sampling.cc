#include <infini/ops/contracts/top_k_top_p_sampling_from_logits.h>

#include "submission.h"

#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::TopKTopPSamplingFromLogits;
constexpr auto device = Device::Type::kNvidia;

Support qualify(const Context &ctx, const Contract::Args &a) {
  constexpr auto limit = std::size_t(std::numeric_limits<std::int32_t>::max());
  const auto rows = a.out.size(0), vocab = a.logits.size(1);
  if (ctx.device.type() != device || !a.logits.IsContiguous() || !a.out.IsContiguous() ||
      (a.indices && !a.indices->IsContiguous()) || a.logits.dtype() == DataType::kFloat64 ||
      vocab > limit || rows > limit || (rows && !a.logits.size(0)))
    return Support::No("pinned FlashInfer sampling requires contiguous NVIDIA data, bounded dimensions and A16/F32 logits");
  constexpr std::size_t overhead = 1024 * 1024 + 8 * 255;
  constexpr std::size_t controls = sizeof(std::int64_t) * 2 + sizeof(float) + sizeof(std::uint8_t);
  const auto budget = std::size_t(std::numeric_limits<std::ptrdiff_t>::max()) - overhead;
  if (rows > budget / controls ||
      (rows && vocab > (budget - rows * controls) / rows / (2 * sizeof(float))))
    return Support::No("sampling workspace size overflows the native address range");
  if (ctx.workspace && reinterpret_cast<std::uintptr_t>(ctx.workspace) % 256)
    return Support::No("pinned FlashInfer sampling workspace must be 256-byte aligned");
  int count = 0;
  if (ctx.device.index() < 0 || cudaGetDeviceCount(&count) != cudaSuccess || ctx.device.index() >= count)
    return Support::No("sampling requires an existing NVIDIA device");
  return Support::Yes();
}

class SamplingPlan final : public sdk::Implementation<Contract> {
public:
  SamplingPlan(const Contract::Args &a, const Contract::Attrs &attrs)
      : order_(attrs.top_k_first ? "top_k_first" : "joint"),
        submission_(a.logits, a.top_k, a.top_p, a.indices, order_, attrs.deterministic, false, a.out) {}

  std::size_t workspace_size_in_bytes() const override { return submission_.workspace_size_in_bytes(); }

  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) override {
    submission_.run(static_cast<cudaStream_t>(ctx.stream), ctx.workspace, ctx.workspace_size_in_bytes,
                    a.logits, a.top_k, a.top_p, a.indices, order_, attrs.deterministic, false,
                    a.seed, a.offset, a.out, nvidia_flashinfer::RngEncoding::SignedBits);
  }

private:
  const std::string order_;
  nvidia_flashinfer::Submission submission_;
};

struct nvidia_flashinfer_sampling final {
  static void publish(sdk::Registry &registry);
};

void nvidia_flashinfer_sampling::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_SAMPLING_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.top_k_top_p_sampling_from_logits.16:") + Contract::hash;
#else
  const std::string id = "nvidia.flashinfer.top_k_top_p_sampling_from_logits";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &) { return qualify(ctx, a); },
      [](const Context &, const Contract::Args &a, const Contract::Attrs &attrs) {
        return std::make_unique<SamplingPlan>(a, attrs);
      },
      device});
#ifdef INFINIOPS_NVIDIA_SAMPLING_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_flashinfer_sampling)
