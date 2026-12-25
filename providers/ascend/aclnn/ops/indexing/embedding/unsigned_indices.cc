#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/embedding.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_embedding.h>
#include <aclnnop/aclnn_clamp.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::Embedding> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return a.input.ndim() && a.input.dtype() == DataType::kUInt32 && !v.max_norm &&
           available(c, {&a.input, &a.weight, &a.out})
        ? Support::Yes() : Support::No("Ascend Embedding conversion requires supported views and stream scratch");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    // Valid table offsets fit signed INT32 for this bounded domain.
    Buffer raw(c, a.input, ACL_INT32), safe(c, a.input, ACL_INT32);
    Buffer table(c, a.weight, dtype(a.weight)), result(c, a.out, dtype(a.out));
    ascend::aclnn::transfer_view(c, a.input, raw.data(), false);
    table.read(c, a.weight);
    auto lo = scalar(std::int32_t(0), ACL_INT32);
    auto hi = scalar(std::int32_t(a.weight.size(0) - 1), ACL_INT32);
    submit<aclnnClampGetWorkspaceSize, aclnnClamp>(c, "Ascend Clamp", raw.get(), lo.get(), hi.get(), safe.get());
    submit<aclnnEmbeddingGetWorkspaceSize, aclnnEmbedding>(c, "Ascend Embedding", table.get(), safe.get(), result.get());
    result.write(c, a.out);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
