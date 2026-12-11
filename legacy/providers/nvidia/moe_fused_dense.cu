#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/nvidia/cuda/common/moe_device_guard.h"
#include "../../../providers/nvidia/cutlass/moe_fused_dense/submission.h"

namespace infini::ops {
namespace {
class NvidiaMoeFusedDense final : public MoeFusedDense {
public:
  NvidiaMoeFusedDense(Tensor output, Tensor hidden, Tensor w13, Tensor w2,
                    Tensor weights, Tensor ids, Tensor sorted, Tensor experts, Tensor total,
                    std::size_t block_size, std::optional<Tensor> bias1, std::optional<Tensor> bias2)
      : MoeFusedDense(output, hidden, w13, w2, weights, ids, sorted, experts, total,
                     block_size, bias1, bias2),
        geometry_(nvidia_moe_dense::describe(hidden, w13, w2, ids, sorted, experts, block_size)) {
    moe_detail::Require(nvidia_moe_dense::supports_layout(hidden, w13, w2));
  }

  static bool supports(Tensor output, Tensor hidden, Tensor w13, Tensor w2, Tensor weights,
                       Tensor ids, Tensor sorted, Tensor experts, Tensor total, std::size_t block_size,
                       std::optional<Tensor> bias1, std::optional<Tensor> bias2) {
    return MoeFusedDense::supports(output, hidden, w13, w2, weights, ids, sorted, experts, total,
                                   block_size, bias1, bias2) &&
           nvidia_moe_dense::supports_layout(hidden, w13, w2);
  }

  std::size_t workspace_size_in_bytes() const override {
    return nvidia_moe_dense::workspace_size(geometry_);
  }

  void operator()(Tensor output, Tensor hidden, Tensor w13, Tensor w2,
                  Tensor weights, Tensor ids, Tensor sorted, Tensor experts, Tensor total,
                  std::size_t block_size, std::optional<Tensor> bias1,
                  std::optional<Tensor> bias2) const override {
    MoeDeviceGuard guard(metadata_[0].device().index());
    Invocation(output, hidden, w13, w2, weights, ids, sorted, experts, total, block_size, bias1, bias2);
    moe_detail::Require(nvidia_moe_dense::supports_layout(hidden, w13, w2));
    std::vector<Tensor> views{output, hidden, w13, w2, weights, ids, sorted, experts, total};
    if (bias1)
      views.push_back(*bias1);
    if (bias2)
      views.push_back(*bias2);
    moe_detail::Workspace(workspace_, workspace_size_in_bytes_, workspace_size_in_bytes(), views);
    const nvidia_moe_dense::Bindings bindings{output.data(), hidden.data(), w13.data(), w2.data(),
        weights.data(), ids.data(), sorted.data(), experts.data(), total.data(),
        bias1 ? bias1->data() : nullptr, bias2 ? bias2->data() : nullptr};
    nvidia_moe_dense::submit(static_cast<cudaStream_t>(stream_), workspace_, workspace_size_in_bytes_,
                             geometry_, bindings);
  }

private:
  const nvidia_moe_dense::Geometry geometry_;
};
} // namespace

namespace sdk {
INFINIOPS_INTERNAL void register_lm_native_nvidia_moe_fused_dense_0(Registry &registry) {
  compat::add_overload<MoeFusedDense, NvidiaMoeFusedDense, compat::MoeFusedDenseOverload0>(
      registry, "MoeFusedDense", "lm.native.nvidia.moe_fused_dense.0", Device::Type::kNvidia, 0,
      compat::legacy_interface_only);
}
} // namespace sdk
} // namespace infini::ops
