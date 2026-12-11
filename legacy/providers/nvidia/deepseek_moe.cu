#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/nvidia/cublas/deepseek_moe/engine.h"

namespace infini::ops {
namespace {
class NvidiaDeepseekMoe final : public DeepseekMoe {
public:
  NvidiaDeepseekMoe(Tensor output, Tensor hidden, Tensor ids, Tensor weights,
                    const std::vector<Tensor> gate, const std::vector<Tensor> up,
                    const std::vector<Tensor> down, std::size_t intermediate, std::size_t num_experts)
      : DeepseekMoe(output, hidden, ids, weights, gate, up, down, intermediate, num_experts),
        execution_(nvidia_deepseek_moe::Execution::prepare_legacy(
            output.device().index(), nvidia_deepseek_moe::describe(hidden, ids, intermediate, num_experts),
            {output, hidden, ids, weights, gate, up, down},
            [](bool supported) { moe_detail::Require(supported); })) {}

  static bool supports(Tensor output, Tensor hidden, Tensor ids, Tensor weights,
                       const std::vector<Tensor> gate, const std::vector<Tensor> up,
                       const std::vector<Tensor> down, std::size_t intermediate, std::size_t num_experts) {
    return DeepseekMoe::supports(output, hidden, ids, weights, gate, up, down, intermediate, num_experts) &&
           nvidia_deepseek_moe::supports_layout(hidden, gate, up, down, intermediate);
  }

  std::size_t workspace_size_in_bytes() const override {
    return execution_.workspace_size_in_bytes<true>();
  }

  void operator()(Tensor output, Tensor hidden, Tensor ids, Tensor weights,
                  const std::vector<Tensor> gate, const std::vector<Tensor> up,
                  const std::vector<Tensor> down, std::size_t intermediate,
                  std::size_t num_experts) const override {
    execution_.run_legacy(metadata_[0].device().index(), static_cast<cudaStream_t>(stream_),
                         workspace_, workspace_size_in_bytes_, {output, hidden, ids, weights, gate, up, down},
        [&] { Invocation(output, hidden, ids, weights, gate, up, down, intermediate, num_experts); },
        [](bool supported) { moe_detail::Require(supported); },
        [&] {
          moe_detail::Workspace(workspace_, workspace_size_in_bytes_, workspace_size_in_bytes(),
                                Collect(output, hidden, ids, weights, gate, up, down));
        },
        [&] {
          return nvidia_deepseek_moe::Bindings{output.data(), hidden.data(), ids.data(),
                                               weights.data(), gate, up, down};
        });
  }

private:
  const nvidia_deepseek_moe::Execution execution_;
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_deepseek_moe_0(Registry &registry) {
  compat::add_overload<DeepseekMoe, NvidiaDeepseekMoe, compat::DeepseekMoeOverload0>(
      registry, "DeepseekMoe", "lm.native.nvidia.deepseek_moe.0", Device::Type::kNvidia, 0,
      compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
