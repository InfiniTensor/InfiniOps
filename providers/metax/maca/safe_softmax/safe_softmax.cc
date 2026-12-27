#include <infini/ops/contracts/safe_softmax.h>
#include <infini/ops/contracts/softmax.h>
#include "../common/primary_handle.h"
#include "../training_backend.h"
#ifdef INFINIOPS_METAX_STAGED_SAFE_SOFTMAX
#include "staged_plan.cuh"
#endif

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <utility>

namespace {
using namespace infini::ops;
using Contract = contracts::SafeSoftmax;
using Backend = metax_training::Backend;
using Softmax = contracts::Softmax;
constexpr unsigned threads = 128;
constexpr unsigned width = 4096;

// The regular Softmax plan determines every unmasked probability, including
// NaNs. If any first-tile value differs from -Inf we can skip the rest of
// the row. Otherwise inspect every remaining input bit before clearing.
__global__ void clear_masked_rows(const float *input, float *out) {
  const unsigned offset = (blockIdx.y * gridDim.x + blockIdx.x) * width + threadIdx.x;
  constexpr unsigned negative_inf = 0xff800000u;
  if (__syncthreads_or(__float_as_uint(input[offset]) != negative_inf)) return;
  unsigned other = 0;
#pragma unroll
  for (unsigned i = threads; i < width; i += threads)
    other |= __float_as_uint(input[offset + i]) ^ negative_inf;
  if (__syncthreads_or(other != 0)) return;
#pragma unroll
  for (unsigned i = 0; i < width; i += threads) out[offset + i] = 0.f;
}

Support supports(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) {
  const auto eligible = [](const Tensor &t) {
    return t.dtype() == DataType::kFloat32 && t.ndim() == 2 && t.size(1) == width &&
           (t.size(0) == 32768 || t.size(0) == 65536) && t.IsContiguous() &&
           reinterpret_cast<std::uintptr_t>(t.data()) % alignof(float) == 0;
  };
  if ((attrs.dim != -1 && attrs.dim != 1) || !eligible(args.input) || !eligible(args.out))
    return Support::No("MetaX SafeSoftmax requires aligned contiguous FP32 32768 or 65536 by 4096 rows");
  if (ctx.device.type() != Backend::device || !ctx.stream || !Backend::current(ctx) ||
      !metax::current_context().context)
    return Support::No("MetaX SafeSoftmax requires a stream on the active context");
  return Support::Yes();
}

class Plan final : public sdk::Implementation<Contract> {
  const metax::ContextIdentity owner_ = metax::current_context();

  sdk::Plan<Softmax> softmax_;

public:
  explicit Plan(sdk::Plan<Softmax> softmax) : softmax_(std::move(softmax)) {}
  std::size_t workspace_size_in_bytes() const override { return softmax_.workspace_size_in_bytes(); }

  Support binding_support(const Context &ctx) const override {
    if (!ctx.stream || !Backend::current(ctx) || !owner_.context || !(owner_ == metax::current_context()))
      return Support::No("MetaX SafeSoftmax requires its preparing context");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) override {
    softmax_.run(ctx, {args.input, args.out});
    // A two-dimensional grid fits both qualified row counts exactly.
    const dim3 grid(static_cast<unsigned>(args.input.size(0)) / 2, 2);
    clear_masked_rows<<<grid, threads, 0, static_cast<mcStream_t>(ctx.stream)>>>(
        static_cast<const float *>(args.input.data()), static_cast<float *>(const_cast<void *>(args.out.data())));
    Backend::check_launch();
  }
};

#ifdef INFINIOPS_METAX_DEFAULT_STAGED_SAFE_SOFTMAX
// The staged reduction follows the pinned dense Softmax tree. Other child
// implementations and devices keep the original two submissions.
bool prefer_staged(const Context &ctx, const sdk::Plan<Softmax> &child) {
  mcDeviceProp_t prop{};
  int version = 0;
  return child.provider_id() == std::string("pilot.metax.softmax.0:") + Softmax::hash &&
         !child.workspace_size_in_bytes() &&
         mcRuntimeGetVersion(&version) == mcSuccess && version == 3050 &&
         mcGetDeviceProperties(&prop, ctx.device.index()) == mcSuccess &&
         std::strcmp(prop.name, "MetaX C500") == 0;
}

class PreferredPlan final : public sdk::Implementation<Contract> {
  sdk::Plan<Softmax> child_;
  metax::safe_rows::StagedPlan staged_;

public:
  explicit PreferredPlan(sdk::Plan<Softmax> child) : child_(std::move(child)) {}

  Support binding_support(const Context &ctx) const override {
    return staged_.binding_support(ctx);
  }

  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) override {
    // Check the live binding without submitting the child or retaining its Registry.
    child_.validate_execution(ctx, {args.input, args.out});
    staged_.execute(ctx, args, attrs);
  }
};
#endif

struct metax_maca_safe_softmax final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_safe_softmax::publish(sdk::Registry &registry) {
  const auto id = std::string("metax.maca.safe_softmax:") + Contract::hash;
  const auto check_child = [](const sdk::Registry &local, const Context &ctx,
                              const Contract::Args &args, const Contract::Attrs &attrs) {
    if (!local.has_default(Softmax::key, Backend::device))
      return Support::No("MetaX SafeSoftmax requires a default Softmax provider");
    return local.can_prepare<Softmax>(ctx, {args.input, args.out}, {attrs.dim});
  };
  registry.add_composed<Contract>(
      id, Backend::device, supports, check_child,
      [](const sdk::Registry &local, const Context &ctx, const Contract::Args &args,
         const Contract::Attrs &attrs) {
        return std::make_unique<Plan>(local.prepare<Softmax>(ctx, {args.input, args.out}, {attrs.dim}));
      });
#ifdef INFINIOPS_METAX_STAGED_SAFE_SOFTMAX
  static_assert(width == metax::safe_rows::columns);
  registry.add_variant<Contract>({
      std::string("metax.maca.safe_softmax.staged:") + Contract::hash, Contract::hash, supports,
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<metax::safe_rows::StagedPlan>();
      }, Backend::device});
#endif
#ifdef INFINIOPS_METAX_DEFAULT_STAGED_SAFE_SOFTMAX
  // Neither explicit ID changes its admission or execution semantics.
  const auto preferred = std::string("metax.maca.safe_softmax.prefer_staged:") + Contract::hash;
  registry.add_composed<Contract>(
      preferred, Backend::device, supports, check_child,
      [](const sdk::Registry &local, const Context &ctx, const Contract::Args &args,
         const Contract::Attrs &attrs) -> std::unique_ptr<sdk::Kernel<Contract>> {
        auto child = local.prepare<Softmax>(ctx, {args.input, args.out}, {attrs.dim});
        if (prefer_staged(ctx, child)) return std::make_unique<PreferredPlan>(std::move(child));
        return std::make_unique<Plan>(std::move(child));
      });
  registry.set_default<Contract>(Backend::device, preferred);
#else
  registry.set_default<Contract>(Backend::device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_safe_softmax)
