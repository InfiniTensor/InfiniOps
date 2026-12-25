#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/layer_norm_backward.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_layer_norm_backward.h>
#include <optional>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::LayerNormBackward> {
  static Support supports(const Context &c, const Args &a, const Attrs &) {
    return a.input.dtype() == DataType::kFloat16 && available(c, {&a.input, &a.grad_out})
        ? Support::Yes() : Support::No("Ascend LayerNormBackward requires bounded FP16 views");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    if (!a.grad_input && !a.grad_weight && !a.grad_bias) return;
    Buffer x(c, a.input), dy(c, a.grad_out), mean(c, a.mean), rstd(c, a.rstd);
    std::optional<Buffer> weight, dx, dw, db;
    if (a.grad_input) dx.emplace(c, *a.grad_input);
    if (a.grad_weight) dw.emplace(c, *a.grad_weight);
    if (a.grad_bias) db.emplace(c, *a.grad_bias);
    auto shape = axes({std::int64_t(a.input.size(-1))});
    bool requested[]{v.need_grad_input, v.need_grad_weight, v.need_grad_bias};
    std::unique_ptr<aclBoolArray, decltype(&aclDestroyBoolArray)> mask(
        aclCreateBoolArray(requested, 3), aclDestroyBoolArray);
    if (!mask) throw std::runtime_error("Ascend LayerNormBackward could not create output mask");
    x.read(c, a.input);
    dy.read(c, a.grad_out);
    mean.read(c, a.mean);
    rstd.read(c, a.rstd);
    if (a.weight) weight.emplace(c, *a.weight).read(c, *a.weight);
    submit<aclnnLayerNormBackwardGetWorkspaceSize, aclnnLayerNormBackward>(
        c, "Ascend LayerNormBackward", dy.get(), x.get(), shape.get(), mean.get(), rstd.get(),
        weight ? weight->get() : nullptr, nullptr, mask.get(), dx ? dx->get() : nullptr,
        dw ? dw->get() : nullptr, db ? db->get() : nullptr);
    if (dx) dx->write(c, *a.grad_input);
    if (dw) dw->write(c, *a.grad_weight);
    if (db) db->write(c, *a.grad_bias);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
