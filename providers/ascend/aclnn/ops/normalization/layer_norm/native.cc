#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/layer_norm.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_layer_norm.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::LayerNorm> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (!a.out.numel()) return available(c, {}) ? Support::Yes() : Support::No("Ascend requires an active stream");
    return available(c, {&a.input, &a.weight, a.bias ? &*a.bias : nullptr, &a.out})
        ? Support::Yes() : Support::No("Ascend LayerNorm conversion requires supported views and stream scratch");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    Buffer x(c, a.input), weight(c, a.weight), y(c, a.out);
    auto shape = axes({std::int64_t(a.input.size(-1))});
    Shape rows(a.input.shape().begin(), a.input.shape().end());
    rows.back() = 1;
    Buffer mean(c, rows), rstd(c, rows);
    std::optional<Buffer> bias;
    x.read(c, a.input);
    weight.read(c, a.weight);
    if (a.bias) bias.emplace(c, *a.bias).read(c, *a.bias);
    submit<aclnnLayerNormGetWorkspaceSize, aclnnLayerNorm>(c, "Ascend LayerNorm", x.get(), shape.get(), weight.get(),
        bias ? bias->get() : nullptr, v.eps, y.get(), mean.get(), rstd.get());
    y.write(c, a.out);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
