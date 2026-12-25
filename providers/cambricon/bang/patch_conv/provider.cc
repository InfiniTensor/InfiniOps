#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/convolution.h>
#include "kernel.h"
#include <climits>
#include <memory>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::Convolution;
constexpr auto device = Device::Type::kCambricon;

bool depthwise(const Contract::Args &a, const Contract::Attrs &attrs) {
  return !a.bias && std::size_t(attrs.groups) == a.input.size(1) &&
         a.input.size(1) == a.out.size(1) && a.input.size(2) == 1 &&
         a.weight.size(2) == 1 && attrs.padding[0] == 0 &&
         a.input.size(3) <= cambricon::max_line && a.out.size(3) <= cambricon::max_line &&
         a.weight.size(3) <= cambricon::max_taps && attrs.stride[0] == 1 &&
         attrs.stride[1] == 1 && attrs.dilation[0] == 1 && attrs.dilation[1] == 1;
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
  if (depthwise(a, attrs)) return Support::Yes();
  if (attrs.groups != 1) return Support::No("BANG patch Convolution supports group one");
  if (a.input.size(2) % a.weight.size(2) || a.input.size(3) % a.weight.size(3) ||
      a.weight.numel() / a.weight.size(0) > 1024)
    return Support::No("BANG patch Convolution needs complete patch rows and at most 1024 elements per kernel");
  for (int i = 0; i < 2; ++i) {
    if (attrs.dilation[i] != 1 || attrs.padding[i] != 0 ||
        attrs.stride[i] != static_cast<std::int64_t>(a.weight.size(i + 2)))
      return Support::No("BANG patch Convolution requires non-overlapping patches, unit dilation and zero padding");
  }
  return Support::Yes();
}

class Plan final : public sdk::Implementation<Contract> {
public:
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) override {
    if (depthwise(a, attrs)) {
      const cambricon::DepthwiseShape layout{
          int(a.input.size(0)*a.input.size(1)), int(a.input.size(1)),
          int(a.input.size(3)), int(a.out.size(3)), int(a.weight.size(3)),
          int(attrs.padding[1])};
      cambricon::depthwise(a.input.data(),a.weight.data(),const_cast<void *>(a.out.data()),
                           layout,static_cast<cnrtQueue_t>(ctx.stream));
      return;
    }
    const cambricon::PatchLayout layout{int(a.input.size(0)), int(a.out.size(1)), int(a.out.size(3)),
                                       int(a.weight.size(3)), int(a.weight.size(2)),
                                       int(a.out.size(2)), int(a.input.size(1))};
    cambricon::launch_patch_conv(a.input.data(), a.weight.data(), a.bias ? a.bias->data() : nullptr,
                                 const_cast<void *>(a.out.data()), layout,
                                 static_cast<cnrtQueue_t>(ctx.stream));
  }
};

struct Spatial final : sdk::Implementation<Contract> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &v) {
    int active = -1;
    if (!ctx.stream || cnrtGetDevice(&active) != cnrtSuccess || active != ctx.device.index() ||
        a.out.numel() > 65536 || a.input.size(1) > INT_MAX || v.groups > INT_MAX)
      return Support::No("small spatial convolution on active MLU only");
    if (!a.out.numel()) return Support::Yes();
    auto limit = (1u << 23) / a.out.numel();
    for (std::size_t d = 2; d < a.input.ndim(); ++d) {
      if (a.weight.size(d) > limit || a.input.size(d) > INT_MAX || v.stride[d-2] > INT_MAX ||
          v.padding[d-2] > INT_MAX || v.dilation[d-2] > INT_MAX)
        return Support::No("convolution geometry exceeds native limits");
      limit /= a.weight.size(d);
    }
    return a.weight.size(1) <= limit ? Support::Yes() : Support::No("convolution exceeds reduction budget");
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    cambricon::SpatialLayout s{};
    s.rank = a.input.ndim() - 2;
    s.count = a.out.numel();
    s.inputs = a.weight.size(1);
    s.channels = a.out.size(1);
    s.groups = v.groups;
    s.taps = s.plane = 1;
    for (int i = 0; i < s.rank; ++i) {
      s.extent[i] = a.input.size(i+2);
      s.filter[i] = a.weight.size(i+2);
      s.output[i] = a.out.size(i+2);
      s.taps *= s.filter[i];
      s.plane *= s.output[i];
      s.stride[i] = v.stride[i];
      s.padding[i] = v.padding[i];
      s.dilation[i] = v.dilation[i];
    }
    for (int i = 0; i < s.rank + 2; ++i) {
      s.x[i] = a.input.stride(i);
      s.w[i] = a.weight.stride(i);
      s.y[i] = a.out.stride(i);
    }
    if (a.bias) s.bias = a.bias->stride(0);
    const int type = a.input.dtype() == DataType::kFloat32 ? 0 : a.input.dtype() == DataType::kFloat16 ? 1 : 2;
    cambricon::spatial(a.input.data(), a.weight.data(), a.bias ? a.bias->data() : nullptr,
                       const_cast<void *>(a.out.data()), s, type, static_cast<cnrtQueue_t>(ctx.stream));
  }
};

struct cambricon_bang_patch_conv final {
  static void publish(sdk::Registry &r);
};

void cambricon_bang_patch_conv::publish(sdk::Registry &r) {
  const auto id = std::string("cambricon.bang.patch_conv:") + Contract::hash;
  r.add<Contract>({id, Contract::hash, qualify,
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<Plan>();
      }, device});
  auto general = sdk::source::make_provider<Spatial>("cambricon.bang.spatial");
  general.device = device;
  r.add_domain<Contract>(std::move(general));
  r.set_default<Contract>(device, id);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_patch_conv)
