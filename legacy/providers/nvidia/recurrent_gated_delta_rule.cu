#include "../../common/direct_registration.h"

#include "../../../providers/nvidia/cuda/recurrent_gated_delta_rule/engine.h"

namespace infini::ops {
namespace {
class NvidiaRecurrentDelta final : public RecurrentGatedDeltaRule {
public:

  NvidiaRecurrentDelta(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor initial_state,
                       std::optional<Tensor> initial_state_indices,
                       std::optional<Tensor> final_state_indices, Tensor out,
                       std::optional<Tensor> final_state, bool use_qk_l2norm)
      : RecurrentGatedDeltaRule(q, k, v, g, beta, initial_state, initial_state_indices,
                                final_state_indices, out, final_state, use_qk_l2norm),
        execution_(prepare_execution(q, v)) {}

#if defined(INFINIOPS_EXTENDED_DEVICE_CAPTURE)
  // Prepared layout and device-resident inputs are retained by the graph
  // owner. Submission enqueues only the kernel on the supplied stream.
  bool capture_safe() const override { return true; }
#endif
  // The legacy and public contracts differ for invalid device indices
  // and omitted state updates. Never infer their equivalence from shapes.
  template<class Args>
  bool accepts_projection(const Args &args, bool invocation) const {
    if (std::get<6>(args) || std::get<7>(args) || !std::get<9>(args)) return false;
    if (invocation)
      CheckInvocation(Views{std::get<0>(args), std::get<1>(args), std::get<2>(args),
                            std::get<3>(args), std::get<4>(args), std::get<5>(args),
                            std::get<6>(args), std::get<7>(args), std::get<8>(args),
                            std::get<9>(args)}, std::get<10>(args));
    return true;
  }

  void operator()(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor initial_state,
                  std::optional<Tensor> initial_state_indices, std::optional<Tensor> final_state_indices,
                  Tensor out, std::optional<Tensor> final_state, bool use_qk_l2norm) const override {
    const Views views{q, k, v, g, beta, initial_state, initial_state_indices,
                      final_state_indices, out, final_state};
    CheckInvocation(views, use_qk_l2norm);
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
} // namespace infini::ops

INFINIOPS_LEGACY_DIRECT(nvidia_recurrent_gated_delta_rule_0, NvidiaRecurrentDelta)
