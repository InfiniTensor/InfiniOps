#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/nvidia/cuda/recurrent_gated_delta_rule/engine.h"

#ifdef INFINIOPS_LEGACY_TUNING
#include "profile.h"
#include <infini/ops/contracts/recurrent_gated_delta_rule.h>
#endif

namespace infini::ops {
namespace {
class NvidiaRecurrentDelta final : public RecurrentGatedDeltaRule
#ifdef INFINIOPS_LEGACY_TUNING
    , public compat::SelectableAdapter
#endif
{
#ifdef INFINIOPS_LEGACY_TUNING
  compat::ProjectedPlan<contracts::RecurrentGatedDeltaRule> alternative_;
#endif

public:
#ifdef INFINIOPS_LEGACY_TUNING
  template <class Tuple>
  void prepare_alternative(const Context &ctx, const Tuple &args, compat::Preparation purpose) {
    // The frozen kernel clears output for invalid indices, whereas the
    // typed contract preserves it. Index contents are dynamic device data:
    // neither a shape key nor a successful sample can prove equivalence.
    if (std::get<6>(args) || std::get<7>(args))
      return;
    if (!std::get<9>(args)) return;
    alternative_.bind(ctx, {std::get<0>(args), std::get<1>(args), std::get<2>(args),
                            std::get<3>(args), std::get<4>(args), std::get<5>(args),
                            std::get<6>(args), std::get<7>(args), std::get<8>(args),
                            std::get<9>(args)}, {norm_}, purpose, true);
  }
  void disable_alternative() { alternative_.disable(); }
#endif

  NvidiaRecurrentDelta(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor initial_state,
                       std::optional<Tensor> initial_state_indices,
                       std::optional<Tensor> final_state_indices, Tensor out,
                       std::optional<Tensor> final_state, bool use_qk_l2norm)
      : RecurrentGatedDeltaRule(q, k, v, g, beta, initial_state, initial_state_indices,
                                final_state_indices, out, final_state, use_qk_l2norm),
        execution_(prepare_execution(q, v)) {}

  void operator()(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor initial_state,
                  std::optional<Tensor> initial_state_indices, std::optional<Tensor> final_state_indices,
                  Tensor out, std::optional<Tensor> final_state, bool use_qk_l2norm) const override {
    const Views views{q, k, v, g, beta, initial_state, initial_state_indices,
                      final_state_indices, out, final_state};
    CheckInvocation(views, use_qk_l2norm);
#ifdef INFINIOPS_LEGACY_TUNING
    if (alternative_) {
      Context ctx(q.device());
      ctx.stream = stream_;
      if (alternative_.run(ctx, {q, k, v, g, beta, initial_state, initial_state_indices,
                                 final_state_indices, out, final_state}, {norm_}))
        return;
    }
#endif
    execution_.run<true>(device_.index(), static_cast<cudaStream_t>(stream_), [&] {
      nvidia_recurrent_delta::Buffers buffers{};
      for (std::size_t i = 0; i < views.size(); ++i)
        buffers[i] = views[i] ? views[i]->data() : nullptr;
      return buffers;
    });
  }

private:
  nvidia_recurrent_delta::Execution prepare_execution(const Tensor &q, const Tensor &v) const {
    nvidia_recurrent_delta::Views views{};
    for (std::size_t i = 0; i < metadata_.size(); ++i)
      views[i] = metadata_[i] ? &*metadata_[i] : nullptr;
    return nvidia_recurrent_delta::Execution::prepare_legacy(
        device_, {B_, Hv_, D_, data_type_, gate_type_}, q.size(1), v.size(3), Hk_, views, norm_);
  }

  nvidia_recurrent_delta::Execution execution_;
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_recurrent_gated_delta_rule_0(Registry &registry) {
  compat::add_overload<RecurrentGatedDeltaRule, NvidiaRecurrentDelta, compat::RecurrentGatedDeltaRuleOverload0>(
      registry, "RecurrentGatedDeltaRule", "lm.native.nvidia.recurrent_gated_delta_rule.0",
      Device::Type::kNvidia, 0, compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
