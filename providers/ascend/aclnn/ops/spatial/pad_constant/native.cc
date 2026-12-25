#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/pad_constant.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_fill_scalar.h>
#include <cstring>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::PadConstant> {
  static Support supports(const Context &c, const Args &a, const Attrs &) {
    if (!a.out.numel()) return available(c, {}) ? Support::Yes() : Support::No("Ascend requires an active stream");
    const auto width = a.input.stride(-1) == 1 ? a.input.size(-1) : 1;
    return available(c, {&a.out}) && (!a.input.numel() || a.input.numel() / width <= 1024)
        ? Support::Yes() : Support::No("Ascend PadConstant requires bounded row transfers and stream scratch");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    // Fill a packed output first. A no-padding alias is safe because no
    // destination writes can reach user storage before the reads complete.
    const bool wide = a.out.dtype() == DataType::kFloat64;
    Buffer out(c, a.out, wide ? ACL_INT64 : dtype(a.out));
    std::int64_t bits;
    std::memcpy(&bits, &v.value, sizeof(bits));
    auto constant = wide ? scalar(bits, ACL_INT64) : scalar(v.value, ACL_DOUBLE);
    submit<aclnnInplaceFillScalarGetWorkspaceSize, aclnnInplaceFillScalar>(
        c, "Ascend PadConstant fill", out.get(), constant.get());
    const std::size_t width = a.input.stride(-1) == 1 ? a.input.size(-1) : 1;
    for (std::size_t i = 0; i < a.input.numel(); i += width) {
      std::size_t q = i, offset = 0, stride = 1;
      for (auto j = a.input.ndim(); j-- > 0;) {
        const auto pair = 2 * (a.input.ndim() - 1 - j);
        const auto left = pair < v.padding.size() ? v.padding[pair] : 0;
        offset += (q % a.input.size(j) + left) * stride;
        q /= a.input.size(j);
        stride *= a.out.size(j);
      }
      ascend::aclnn::copy_bytes(c, static_cast<char *>(out.data()) + offset * a.out.element_size(),
          ascend::aclnn::at_offset(a.input, ascend::aclnn::view_offset(a.input, i)),
          width * a.input.element_size());
    }
    ascend::aclnn::transfer_view(c, a.out, out.data(), true);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
