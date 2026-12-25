#include <infini/ops/contracts/rotary_embedding.h>

#include "../../../common/cuda_style/rotary_embedding/domain.h"
#include "../../../common/cuda_style/rotary_embedding/packed_geometry.h"
#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::RotaryEmbedding;
constexpr auto device = Device::Type::kNvidia;

class RotaryPlan final : public sdk::Implementation<Contract> {
public:
  RotaryPlan(const Contract::Args &args, const Contract::Attrs &attrs)
      : geometry_(cuda_style::packed_rotary_geometry(
            args.positions, args.query, args.key, args.cos_sin_cache, attrs.head_size,
            attrs.rope_dim_offset, attrs.is_neox, attrs.inverse)) {}

  bool capture_safe() const override { return true; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    nvidia_rotary::submit(static_cast<cudaStream_t>(context.stream), geometry_,
        args.query.dtype(), args.cos_sin_cache.dtype(),
        static_cast<const std::int64_t *>(args.positions.data()), const_cast<void *>(args.query.data()),
        args.key ? const_cast<void *>(args.key->data()) : nullptr, args.cos_sin_cache.data());
  }

private:
  cuda_style::RotaryGeometry geometry_;
};

struct nvidia_cuda_rotary_embedding final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_rotary_embedding::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_ROTARY_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.rotary_embedding.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.rotary_embedding";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        if (context.device.type() != device)
          return Support::No("NVIDIA rotary embedding requires an NVIDIA context");
        return cuda_style::packed_rotary_domain(args.positions, args.query, args.key, args.cos_sin_cache);
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<RotaryPlan>(args, attrs);
      },
      device});
#ifdef INFINIOPS_NVIDIA_ROTARY_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_rotary_embedding)
