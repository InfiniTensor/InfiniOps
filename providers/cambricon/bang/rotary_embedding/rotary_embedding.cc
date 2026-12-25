#include <infini/ops/contracts/rotary_embedding.h>

#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::RotaryEmbedding;
constexpr auto device = Device::Type::kCambricon;

Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &) {
  if (context.device.type() != device)
    return Support::No("wrong provider device");
  const auto &positions = args.positions;
  // The frozen kernel reads positions and coordinates linearly. The other
  // strides are passed to the device separately.
  if (positions.stride(-1) != 1 ||
      (positions.ndim() == 2 && positions.stride(0) != positions.size(1)) ||
      args.cos_sin_cache.stride(1) != 1 || args.query.stride(-1) != 1 ||
      (args.key && args.key->stride(-1) != 1))
    return Support::No("Cambricon RoPE requires contiguous positions and head/cache coordinates");
  return Support::Yes();
}

cambricon::RotaryGeometry prepare_geometry(const Contract::Args &args, const Contract::Attrs &attrs) {
  const auto rank = args.positions.ndim();
  const auto tokens = args.positions.numel();
  const auto head_size = static_cast<std::size_t>(attrs.head_size);
  const auto get_heads = [&](const Tensor &tensor) -> cambricon::RotaryHeads {
    return {tokens ? tensor.numel() / tokens / head_size : 0,
            rank == 2 ? tensor.stride(0) : 0, tensor.stride(rank - 1),
            tensor.ndim() == rank + 2 ? tensor.stride(-2) : attrs.head_size};
  };
  return {tokens, rank == 2 ? args.positions.size(1) : tokens,
          args.cos_sin_cache.size(1), static_cast<std::size_t>(attrs.rope_dim_offset),
          args.cos_sin_cache.stride(0), get_heads(args.query),
          args.key ? get_heads(*args.key) : cambricon::RotaryHeads{},
          attrs.is_neox, attrs.inverse};
}

class RotaryKernel final : public sdk::Implementation<Contract> {
public:
  RotaryKernel(const Contract::Args &args, const Contract::Attrs &attrs)
      : geometry_(prepare_geometry(args, attrs)), submission_(args.query.device()) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    submission_.run(context.stream, geometry_, args.query.dtype(), args.cos_sin_cache.dtype(),
                    args.positions, args.query, args.key, args.cos_sin_cache);
  }

private:
  cambricon::RotaryGeometry geometry_;
  cambricon::RotarySubmission submission_;
};

struct cambricon_bang_rotary_embedding final {
  static void publish(sdk::Registry &registry);
};

void cambricon_bang_rotary_embedding::publish(sdk::Registry &registry) {
  const std::string id = std::string("pilot.cambricon.rotary_embedding.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash, supports,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<RotaryKernel>(args, attrs);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_rotary_embedding)
