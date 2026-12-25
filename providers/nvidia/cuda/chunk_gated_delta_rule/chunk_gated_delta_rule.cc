#include <infini/ops/contracts/chunk_gated_delta_rule.h>

#include "engine.h"

namespace {
using namespace infini::ops;
using Contract = contracts::ChunkGatedDeltaRule;
using rules::state_pool_detail::pointer;
constexpr auto device = Device::Type::kNvidia;

nvidia_chunk_delta::Geometry geometry(const Contract::Args &a) {
  return {a.cu_seqlens ? a.cu_seqlens->size(0) - 1 : a.q.size(0),
          a.v.size(2), a.q.size(3), a.q.dtype(), a.g.dtype()};
}

nvidia_chunk_delta::Views views(const Contract::Args &a) {
  return {&a.q, &a.k, &a.v, &a.g, &a.beta, &a.initial_state,
          pointer(a.cu_seqlens), pointer(a.initial_state_indices), pointer(a.final_state_indices),
          &a.out, pointer(a.final_state)};
}

class ChunkDeltaPlan final : public sdk::Implementation<Contract> {
public:
  ChunkDeltaPlan(const Context &context, const Contract::Args &a, const Contract::Attrs &attrs)
      : execution_(nvidia_chunk_delta::Execution::prepare_modern(
            context.device.index(), geometry(a), views(a), attrs.use_qk_l2norm)) {}

  std::size_t workspace_size_in_bytes() const override { return execution_.workspace_size_in_bytes(); }

  // The fixed implementation uses host replay for packed or indexed state.
  void execute(const Context &context, const Contract::Args &a, const Contract::Attrs &) override {
    execution_.run<false>(context.device.index(), static_cast<cudaStream_t>(context.stream),
                          context.workspace, context.workspace_size_in_bytes, [&a] {
      const auto data = [](const std::optional<Tensor> &tensor) {
        return tensor ? tensor->data() : nullptr;
      };
      return nvidia_chunk_delta::Buffers{a.q.data(), a.k.data(), a.v.data(), a.g.data(), a.beta.data(),
          a.initial_state.data(), data(a.cu_seqlens), data(a.initial_state_indices), data(a.final_state_indices),
          a.out.data(), data(a.final_state)};
    });
  }

private:
  nvidia_chunk_delta::Execution execution_;
};

struct nvidia_cuda_chunk_gated_delta_rule final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_chunk_gated_delta_rule::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_CHUNK_DELTA_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.chunk_gated_delta_rule.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.chunk_gated_delta_rule";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        return nvidia_chunk_delta::qualify(context.device.index(), geometry(args), views(args));
      },
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<ChunkDeltaPlan>(context, args, attrs);
      },
      device});
#ifdef INFINIOPS_NVIDIA_CHUNK_DELTA_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_chunk_gated_delta_rule)
