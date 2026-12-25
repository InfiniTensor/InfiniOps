#include <infini/ops/contracts/max_pool2d_backward.h>
#include "launch.h"
#include <climits>

namespace {
using namespace infini::ops;
using Contract = contracts::MaxPool2dBackward;
constexpr auto device = Device::Type::kCambricon;
Support qualify(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
  int active = -1;
  const auto &input = args.input;
  const auto &grad = args.grad_out;
  if (!context.stream || cnrtGetDevice(&active) != cnrtSuccess || active != context.device.index() ||
      input.ndim() != 4 || !input.numel() || !grad.numel() || input.numel() > INT_MAX ||
      grad.numel() > INT_MAX || input.size(2) * input.size(3) > 16384 ||
      grad.size(2) * grad.size(3) > 4096 || attrs.ceil_mode ||
      attrs.dilation[0] != 1 || attrs.dilation[1] != 1 ||
      attrs.kernel[0] > 7 || attrs.kernel[1] > 7 ||
      !input.IsContiguous() || !grad.IsContiguous() || !args.indices.IsContiguous() ||
      !args.grad_input.IsContiguous())
    return Support::No("Cambricon maxpool backward requires bounded contiguous FP32 NCHW and current queue");
  return Support::Yes();
}
class Plan final : public sdk::Implementation<Contract> {
 public:
  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &) override {
    launch_maxpool_backward(args.grad_out.data(), args.indices.data(), const_cast<void *>(args.grad_input.data()),
        int(args.input.size(0) * args.input.size(1)), int(args.input.size(2) * args.input.size(3)),
        int(args.grad_out.size(2) * args.grad_out.size(3)), static_cast<cnrtQueue_t>(context.stream));
  }
};
struct cambricon_bang_maxpool_backward final {
  static void publish(sdk::Registry &registry);
};

void cambricon_bang_maxpool_backward::publish(sdk::Registry &registry) {
  const auto id = std::string("cambricon.bang.maxpool_backward:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, qualify,
      [](const Context &, const Contract::Args &, const Contract::Attrs &) { return std::make_unique<Plan>(); }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_maxpool_backward)
