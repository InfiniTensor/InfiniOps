#include "kernel.h"
#include <infini/ops/contracts/layer_norm_training.h>
#include <climits>
#include <cmath>
#include <memory>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::LayerNormTraining;
constexpr auto device = Device::Type::kCambricon;

Support qualify(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attr) {
  // The v1 rule checks ranks, dtype agreement, affine shape, density and disjointness.
  const auto &x = a.input;
  if (ctx.device.type() != device || x.device() != ctx.device || !ctx.stream ||
      x.dtype() != DataType::kBFloat16 || !x.numel() || x.numel() > INT_MAX / 4 ||
      x.size(x.ndim() - 1) > cambricon::norm_width_limit ||
      !std::isfinite(static_cast<float>(attr.eps)))
    return Support::No("BANG LayerNormTraining requires dense BF16 rows within NRAM and FP32 epsilon");
  int active = -1;
  if (cnrtGetDevice(&active) != cnrtSuccess || active < 0 ||
      static_cast<std::size_t>(active) != ctx.device.index())
    return Support::No("BANG LayerNormTraining requires the owning device and queue");
  return Support::Yes();
}
class Plan final : public sdk::Implementation<Contract> {
public:
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attr) override {
    cambricon::layer_norm(a.input.data(), a.weight ? a.weight->data() : nullptr,
        a.bias ? a.bias->data() : nullptr, const_cast<void *>(a.out.data()),
        const_cast<void *>(a.mean.data()), const_cast<void *>(a.rstd.data()),
        int(a.mean.numel()), int(a.input.size(a.input.ndim() - 1)),
        static_cast<float>(attr.eps), static_cast<cnrtQueue_t>(ctx.stream));
  }
};
struct cambricon_bang_layer_norm_training final {
  static void publish(sdk::Registry &r);
};

void cambricon_bang_layer_norm_training::publish(sdk::Registry &r) {
  const auto id = std::string("cambricon.bang.layer_norm_training:") + Contract::hash;
  r.add<Contract>({id, Contract::hash, qualify,
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<Plan>();
      }, device});
  r.set_default<Contract>(device, id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_layer_norm_training)
