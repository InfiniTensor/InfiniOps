#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/is_inf.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_abs.h>
#include <aclnnop/aclnn_is_inf.h>
#include <aclnnop/aclnn_eq_scalar.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::IsInf> {
  // A dense FP32 predicate needs no packing, conversion or extra device buffers.
  // The limit in reduced::available applies to the conversion path only.
  static bool direct(const Args &a) {
    return a.input.IsContiguous() && a.out.IsContiguous() &&
           a.out.numel() <= std::numeric_limits<int>::max() / sizeof(float);
  }
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (!a.out.numel()) return available(c, {}) ? Support::Yes() : Support::No("Ascend requires an active stream");
    if (direct(a)) {
      int active = -1;
      if (c.stream && c.device.type() == Device::Type::kAscend &&
          aclrtGetDevice(&active) == ACL_SUCCESS && active == int(c.device.index()))
        return Support::Yes();
      return Support::No("Ascend IsInf requires the active device stream");
    }
    return available(c, {&a.input, &a.out})
        ? Support::Yes() : Support::No("Ascend IsInf conversion requires supported views and stream scratch");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    if (direct(a)) {
      const Shape shape{static_cast<std::int64_t>(a.out.numel())};
      ascend::AclTensorCache x(shape, ACL_FLOAT, nullptr), out(shape, ACL_BOOL, nullptr);
      submit<aclnnIsInfGetWorkspaceSize, aclnnIsInf>(c, "Ascend IsInf",
          ascend::aclnn::bind(x, a.input), ascend::aclnn::bind(out, a.out));
      return;
    }
    Buffer x(c, a.input), absolute(c, a.input), mask(c, a.out, ACL_BOOL);
    x.read(c, a.input);
    auto infinity = scalar(std::numeric_limits<float>::infinity(), ACL_FLOAT);
    submit<aclnnAbsGetWorkspaceSize, aclnnAbs>(c, "Ascend Abs", x.get(), absolute.get());
    submit<aclnnEqScalarGetWorkspaceSize, aclnnEqScalar>(c, "Ascend EqScalar", absolute.get(), infinity.get(), mask.get());
    ascend::aclnn::transfer_view(c, a.out, mask.data(), true);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
