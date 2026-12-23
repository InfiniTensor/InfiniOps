#include <infini/ops/contracts/convolution.h>
#include "kernel.h"
#include <climits>
#include <memory>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::Convolution;
constexpr auto device = Device::Type::kCambricon;

bool depthwise_rows(const Contract::Args &a, const Contract::Attrs &attrs) {
  return !a.bias && std::size_t(attrs.groups) == a.input.size(1) &&
         a.out.size(1) == a.input.size(1) && a.input.size(2) == 1 && a.weight.size(2) == 1 &&
         attrs.stride[1] == 1;
}

Support qualify(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) {
  // Convolution v1 validates matching dtype, channels, geometry and aliasing.
  if (ctx.device.type() != device || !ctx.stream || a.out.dtype() != DataType::kBFloat16 ||
      a.input.ndim() != 4)
    return Support::No("BANG Convolution requires BF16 batched image geometry and a queue");
  for (const auto *t : {&a.input, &a.weight, a.bias ? &*a.bias : nullptr, &a.out}) {
    if (t && (!t->IsContiguous() || !t->numel() || t->numel() > INT_MAX / 2))
      return Support::No("BANG Convolution requires positive dense tensors and int32 byte offsets");
  }
  int active = -1;
  if (cnrtGetDevice(&active) != cnrtSuccess || active < 0 || static_cast<std::size_t>(active) != ctx.device.index())
    return Support::No("BANG patch Convolution requires its owning device");
  if (depthwise_rows(a, attrs)) {
    if (attrs.padding[0] != 0 ||
        a.input.size(3) > cambricon::max_line || a.out.size(3) > cambricon::max_line ||
        a.weight.size(3) > cambricon::max_taps || attrs.stride[0] != 1 || attrs.stride[1] != 1 ||
        attrs.dilation[0] != 1 || attrs.dilation[1] != 1)
      return Support::No("BANG depthwise rows require multiplier one and unit stride/dilation within NRAM");
    return Support::Yes();
  }
  if (attrs.groups != 1) return Support::No("BANG patch Convolution supports group one");
  if (a.input.size(2) % a.weight.size(2) || a.input.size(3) % a.weight.size(3) ||
      a.weight.numel() / a.weight.size(0) > cambricon::max_patch_elements)
    return Support::No("BANG patch Convolution requires complete patches fitting the local tile");
  for (int i = 0; i < 2; ++i) {
    if (attrs.dilation[i] != 1 || attrs.padding[i] != 0 ||
        attrs.stride[i] != static_cast<std::int64_t>(a.weight.size(i + 2)))
      return Support::No("BANG patch Convolution requires non-overlapping patches, unit dilation and zero padding");
  }
  return Support::Yes();
}

class Plan final : public sdk::Kernel<Contract> {
public:
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) override {
    if (depthwise_rows(a, attrs)) {
      const cambricon::DepthwiseShape layout{
          int(a.input.size(0)*a.input.size(1)), int(a.input.size(1)),
          int(a.input.size(3)), int(a.out.size(3)), int(a.weight.size(3)),
          int(attrs.padding[1])};
      cambricon::depthwise(a.input.data(),a.weight.data(),const_cast<void *>(a.out.data()),
                           layout,static_cast<cnrtQueue_t>(ctx.stream));
      return;
    }
    const cambricon::PatchLayout layout{
        int(a.input.size(0)), int(a.out.size(1)), int(a.out.size(2)), int(a.out.size(3)),
        int(a.weight.size(3)), int(a.weight.size(2)), int(a.input.size(1))};
    cambricon::launch_patch_conv(a.input.data(), a.weight.data(), a.bias ? a.bias->data() : nullptr,
                                 const_cast<void *>(a.out.data()), layout,
                                 static_cast<cnrtQueue_t>(ctx.stream));
  }
};

void register_provider(sdk::Registry &r) {
  const auto id = std::string("cambricon.bang.patch_conv:") + Contract::hash;
  r.add<Contract>({id, Contract::hash, qualify,
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<Plan>();
      }, device});
  r.set_default<Contract>(device, id);
}
} // namespace
INFINIOPS_REGISTER_PROVIDER_SET(cambricon_bang_patch_conv, register_provider)
