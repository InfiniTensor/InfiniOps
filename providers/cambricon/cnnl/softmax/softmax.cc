#include <infini/ops/contracts/softmax.h>

#include "submission.h"
#include "../common/workspace.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Softmax;
constexpr auto device = Device::Type::kCambricon;

class SoftmaxKernel final : public sdk::Implementation<Contract> {
public:
  SoftmaxKernel(const Contract::Args &args, std::size_t axis)
      : submission_(args.input, axis, args.out) {}

  std::size_t workspace_size_in_bytes() const override {
    return submission_.workspace_size_in_bytes();
  }

  void execute(const Context &ctx, const Contract::Args &args,
               const Contract::Attrs &) override {
    cambricon::cnnl::check_workspace(ctx, workspace_size_in_bytes(), {&args.input, &args.out});
    submission_.execute(ctx.stream, ctx.workspace, ctx.workspace_size_in_bytes, args.input, args.out);
  }

private:
  cambricon::SoftmaxSubmission<true> submission_;
};

struct cambricon_cnnl_softmax final {
  static void publish(sdk::Registry &registry);
};

void cambricon_cnnl_softmax::publish(sdk::Registry &registry) {
  const std::string id = std::string("pilot.cambricon.softmax.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        const auto dtype = args.input.dtype();
        if (dtype != DataType::kFloat32 && dtype != DataType::kFloat16 && dtype != DataType::kBFloat16)
          return Support::No("Cambricon Softmax requires FP16, BF16 or FP32");
        if (args.input.dtype() != args.out.dtype())
          return Support::No("Softmax requires matching storage types");
        std::size_t axis = 0;
        if (!rules::reduction_detail::axis_index(args.input, attrs.dim, axis))
          return Support::No("Cambricon Softmax axis is out of range");
        if (args.out.numel() && (!cambricon::softmax_layout(args.input, axis) ||
                                 !cambricon::softmax_layout(args.out, axis)))
          return Support::No("Cambricon Softmax dimensions around the axis must collapse");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        const auto axis = attrs.dim < 0 ? attrs.dim + static_cast<int64_t>(args.input.ndim()) : attrs.dim;
        return std::make_unique<SoftmaxKernel>(args, static_cast<std::size_t>(axis));
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_cnnl_softmax)
