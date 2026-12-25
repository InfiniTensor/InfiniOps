#include <infini/ops/contracts/moe_fused_dense.h>

#include "../../cuda/common/moe_device_guard.h"
#include "submission.h"

#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::MoeFusedDense;
constexpr auto device = Device::Type::kNvidia;

nvidia_moe_dense::Geometry geometry(const Contract::Args &a, const Contract::Attrs &attrs) {
  return nvidia_moe_dense::describe(a.hidden, a.w13, a.w2, a.ids, a.sorted, a.experts,
                                   static_cast<std::size_t>(attrs.block_size));
}

Support qualify(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) {
  if (ctx.device.type() != device || !nvidia_moe_dense::supports_layout(a.hidden, a.w13, a.w2))
    return Support::No("CUTLASS MoE requires NVIDIA, aligned channel widths and expert matrices");
  constexpr auto limit = std::size_t(std::numeric_limits<std::int32_t>::max());
  if (attrs.block_size <= 0 || static_cast<std::uint64_t>(attrs.block_size) > limit)
    return Support::No("CUTLASS MoE block size exceeds the int32 launch domain");
  const auto g = geometry(a, attrs);
  if (!g.topk || !g.hidden_size || !g.intermediate_size ||
      g.topk > limit || g.num_tokens > limit / g.topk || g.max_num_blocks > limit ||
      g.hidden_size > limit || g.intermediate_size > limit / 2 ||
      g.max_num_tokens_padded > limit / g.hidden_size ||
      g.max_num_tokens_padded > limit / (2 * g.intermediate_size))
    return Support::No("CUTLASS MoE geometry exceeds the int32 launch domain");
  const auto workspace = reinterpret_cast<std::uintptr_t>(ctx.workspace);
  if (workspace % 256)
    return Support::No("CUTLASS MoE workspace must be 256-byte aligned");
  const auto required = workspace ? nvidia_moe_dense::workspace_size(g) : 0;
  for (const auto *t : {&a.output, &a.hidden, &a.w13, &a.w2, &a.weights, &a.ids, &a.sorted,
                        &a.experts, &a.total, a.bias1 ? &*a.bias1 : nullptr,
                        a.bias2 ? &*a.bias2 : nullptr}) {
    if (!t)
      continue;
    const auto address = reinterpret_cast<std::uintptr_t>(t->data());
    const auto item = t->element_size();
    if (t->device() != ctx.device || !t->IsContiguous() ||
        (t->numel() && (!address || address % item || t->numel() > std::numeric_limits<std::size_t>::max() / item)))
      return Support::No("CUTLASS MoE requires contiguous aligned device operands");
    const auto bytes = t->numel() * item;
    if (workspace && bytes && (workspace <= address ? address - workspace < required : workspace - address < bytes))
      return Support::No("CUTLASS MoE workspace overlaps an operand");
  }
  return Support::Yes();
}

class DensePlan final : public sdk::Implementation<Contract> {
public:
  DensePlan(const Contract::Args &a, const Contract::Attrs &attrs)
      : geometry_(geometry(a, attrs)), bytes_(nvidia_moe_dense::workspace_size(geometry_)) {}

  std::size_t workspace_size_in_bytes() const override { return bytes_; }

  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) override {
    MoeDeviceGuard guard(ctx.device.index());
    const nvidia_moe_dense::Bindings bindings{
        const_cast<void *>(a.output.data()), a.hidden.data(), a.w13.data(), a.w2.data(),
        a.weights.data(), a.ids.data(), a.sorted.data(), a.experts.data(), a.total.data(),
        a.bias1 ? a.bias1->data() : nullptr, a.bias2 ? a.bias2->data() : nullptr};
    nvidia_moe_dense::submit(static_cast<cudaStream_t>(ctx.stream), ctx.workspace,
                             ctx.workspace_size_in_bytes, geometry_, bindings);
  }

private:
  const nvidia_moe_dense::Geometry geometry_;
  const std::size_t bytes_;
};

struct nvidia_cutlass_moe_fused_dense final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cutlass_moe_fused_dense::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_MOE_FUSED_DENSE_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.moe_fused_dense.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cutlass.moe_fused_dense";
#endif
  registry.add<Contract>({
      id, Contract::hash, qualify,
      [](const Context &, const Contract::Args &a, const Contract::Attrs &attrs) {
        return std::make_unique<DensePlan>(a, attrs);
      },
      device});
#ifdef INFINIOPS_NVIDIA_MOE_FUSED_DENSE_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cutlass_moe_fused_dense)
