#include <infini/ops/contracts/copy.h>
#include "../../../common/copy/direct_copy.h"

#include "submission.h"
#include "../common/workspace.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Copy;
constexpr auto device = Device::Type::kCambricon;

class CopyKernel final : public sdk::Implementation<Contract> {
public:
  explicit CopyKernel(const Contract::Args &args)
      : submission_(args.input.dtype(), broadcast_strides(args.input, args.out), args.out) {}

  std::size_t workspace_size_in_bytes() const override {
    return submission_.workspace_size_in_bytes();
  }

  void execute(const Context &ctx, const Contract::Args &args,
               const Contract::Attrs &) override {
    if (args.input.data() == args.out.data() && args.input.shape() == args.out.shape() &&
        args.input.strides() == args.out.strides())
      return;
    cambricon::cnnl::check_workspace(ctx, workspace_size_in_bytes(), {&args.input, &args.out});
    submission_.execute(ctx.stream, ctx.workspace, ctx.workspace_size_in_bytes, args.input, args.out);
  }

private:
  static Tensor::Strides broadcast_strides(const Tensor &input, const Tensor &out) {
    Tensor::Strides result(out.ndim(), 0);
    const auto leading = out.ndim() - input.ndim();
    for (std::size_t axis = 0; axis < input.ndim(); ++axis)
      if (input.size(axis) != 1)
        result[leading + axis] = input.stride(axis);
    return result;
  }

  cambricon::CopySubmission<true> submission_;
};

struct cambricon_cnnl_copy final {
  static void publish(sdk::Registry &registry);
};

void cambricon_cnnl_copy::publish(sdk::Registry &registry) {
  const std::string id = std::string("pilot.cambricon.copy.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        if (cambricon::cnnl::data_type(args.input.dtype()) == CNNL_DTYPE_INVALID)
          return Support::No("Copy dtype has no Cambricon CNNL descriptor");
        return Support::Yes();
      },
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &)
          -> std::unique_ptr<sdk::Kernel<Contract>> {
        // For a small transfer CNNL has lower submission overhead
        // than querying an RT context and creating a separate DMA plan.
        if (args.out.numel() >= 64) {
          if (auto direct = movement::DirectCopy::prepare(context, args)) return direct;
        }
        return std::make_unique<CopyKernel>(args);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_cnnl_copy)
