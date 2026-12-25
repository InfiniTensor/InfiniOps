#include "../../common/direct_registration.h"

#include "../../../providers/nvidia/cublas/routed_swiglu_moe/engine.h"

namespace infini::ops {
namespace {
class NvidiaDeepseekMoe final : public DeepseekMoe {
public:
  NvidiaDeepseekMoe(Tensor output, Tensor hidden, Tensor ids, Tensor weights,
                    const std::vector<Tensor> gate, const std::vector<Tensor> up,
                    const std::vector<Tensor> down, std::size_t intermediate, std::size_t num_experts)
      : DeepseekMoe(output, hidden, ids, weights, gate, up, down, intermediate, num_experts),
        geometry_(nvidia_routed_swiglu_moe::describe(hidden, ids, intermediate, num_experts)),
        owner_(NvidiaGemmHandle::Acquire(output.device().index())) {
    moe_detail::Require(nvidia_routed_swiglu_moe::supports_layout(hidden, gate, up, down, intermediate));
  }

  static bool supports(Tensor output, Tensor hidden, Tensor ids, Tensor weights,
                       const std::vector<Tensor> gate, const std::vector<Tensor> up,
                       const std::vector<Tensor> down, std::size_t intermediate, std::size_t num_experts) {
    return DeepseekMoe::supports(output, hidden, ids, weights, gate, up, down, intermediate, num_experts) &&
           nvidia_routed_swiglu_moe::supports_layout(hidden, gate, up, down, intermediate);
  }

  std::size_t workspace_size_in_bytes() const override {
    return nvidia_routed_swiglu_moe::workspace_size(geometry_);
  }

  void operator()(Tensor output, Tensor hidden, Tensor ids, Tensor weights,
                  const std::vector<Tensor> gate, const std::vector<Tensor> up,
                  const std::vector<Tensor> down, std::size_t intermediate,
                  std::size_t num_experts) const override {
    MoeDeviceGuard guard(metadata_[0].device().index());
    Invocation(output, hidden, ids, weights, gate, up, down, intermediate, num_experts);
    if (!geometry_.ntokens) return;
    moe_detail::Require(nvidia_routed_swiglu_moe::supports_layout(hidden, gate, up, down,
                                                               geometry_.intermediate_size));
    moe_detail::Workspace(workspace_, workspace_size_in_bytes_, workspace_size_in_bytes(),
                          Collect(output, hidden, ids, weights, gate, up, down));
    nvidia_routed_swiglu_moe::submit(
        static_cast<cudaStream_t>(stream_), workspace_, workspace_size_in_bytes_, geometry_,
        {output.data(), hidden.data(), ids.data(), weights.data(), gate, up, down}, *owner_);
  }

private:
  const nvidia_routed_swiglu_moe::Geometry geometry_;
  const std::shared_ptr<NvidiaGemmHandle> owner_;
};
} // namespace
} // namespace infini::ops

INFINIOPS_LEGACY_DIRECT(nvidia_deepseek_moe_0, NvidiaDeepseekMoe)
