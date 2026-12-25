#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/fill.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_fill_scalar.h>
#include <cmath>
#include <cstring>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::Fill> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return a.out.dtype() == DataType::kUInt32 && v.value > -1 && v.value < 4294967296.0 &&
           available(c, {&a.out})
        ? Support::Yes() : Support::No("Ascend Fill conversion requires supported views and stream scratch");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    // Preserve all 32 value bits even on CANN builds without UINT32 fill.
    std::uint32_t value = static_cast<std::uint32_t>(std::trunc(v.value));
    std::int32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    auto number = scalar(bits, ACL_INT32);
    Buffer out(c, a.out, ACL_INT32);
    submit<aclnnInplaceFillScalarGetWorkspaceSize, aclnnInplaceFillScalar>(c, "Ascend InplaceFillScalar", out.get(), number.get());
    ascend::aclnn::transfer_view(c, a.out, out.data(), true);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(DOMAIN, Native)
