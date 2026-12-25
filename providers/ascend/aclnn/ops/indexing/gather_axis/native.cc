#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/gather_axis.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_gather_nd.h>
#include <aclnnop/aclnn_clamp.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::GatherAxis> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (!a.out.numel()) return available(c, {}) ? Support::Yes() : Support::No("Ascend requires an active stream");
    return (a.input.dtype() == DataType::kFloat32 || low(a.input.dtype())) && a.input.numel() <= 1024 &&
           available(c, {&a.input, &a.indices, &a.out})
        ? Support::Yes() : Support::No("Ascend GatherAxis conversion requires supported views and stream scratch");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    // Flatten only the outer and trailing coordinates. GatherNd on each
    // plane inserts the index dimensions at the requested logical axis.
    const std::size_t axis = v.axis < 0 ? std::int64_t(a.input.ndim()) + v.axis : v.axis;
    const auto extent = std::int64_t(a.input.size(axis));
    const auto count = std::int64_t(a.indices.numel());
    std::int64_t tail = 1;
    for (auto d = axis + 1; d < a.input.ndim(); ++d) tail *= a.input.size(d);
    Buffer x(c, a.input, dtype(a.input)), out(c, a.out, dtype(a.out));
    Buffer indices(c, Shape{count, 1}, ACL_INT64), safe(c, Shape{count, 1}, ACL_INT64);
    Buffer slice(c, Shape{extent, tail}, dtype(a.input)), result(c, Shape{count, tail}, dtype(a.out));
    auto lo = scalar(-extent, ACL_INT64), hi = scalar(extent - 1, ACL_INT64);
    x.read(c, a.input);
    indices.read(c, a.indices);
    submit<aclnnClampGetWorkspaceSize, aclnnClamp>(c, "Ascend Clamp", indices.get(), lo.get(), hi.get(), safe.get());
    const auto input_bytes = extent * tail * a.input.element_size();
    const auto output_bytes = count * tail * a.input.element_size();
    const auto planes = a.input.numel() / extent / tail;
    for (std::size_t i = 0; i < planes; ++i) {
      ascend::aclnn::copy_bytes(c, slice.data(), static_cast<char *>(x.data()) + i * input_bytes, input_bytes);
      submit<aclnnGatherNdGetWorkspaceSize, aclnnGatherNd>(c, "Ascend GatherNd", slice.get(), safe.get(), true, result.get());
      ascend::aclnn::copy_bytes(c, static_cast<char *>(out.data()) + i * output_bytes, result.data(), output_bytes);
    }
    out.write(c, a.out);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
