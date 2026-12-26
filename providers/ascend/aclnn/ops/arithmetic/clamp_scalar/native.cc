#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/clamp_scalar.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_clamp.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::ClampScalar> {
  // A dense FP32 clamp needs no packing, conversion or extra device buffers.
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
      return Support::No("Ascend ClampScalar requires the active device stream");
    }
    return available(c, {&a.input, &a.out})
        ? Support::Yes() : Support::No("Ascend ClampScalar conversion requires supported views and stream scratch");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    if (!a.out.numel()) return;
    auto lo = scalar(float(v.lower), ACL_FLOAT), hi = scalar(float(v.upper), ACL_FLOAT);
    if (direct(a)) {
      const Shape shape{static_cast<std::int64_t>(a.out.numel())};
      ascend::AclTensorCache x(shape, ACL_FLOAT, nullptr), out(shape, ACL_FLOAT, nullptr);
      submit<aclnnClampGetWorkspaceSize, aclnnClamp>(c, "Ascend Clamp",
          ascend::aclnn::bind(x, a.input), lo.get(), hi.get(), ascend::aclnn::bind(out, a.out));
      return;
    }
    Buffer x(c, a.input), out(c, a.out);
    x.read(c, a.input);
    submit<aclnnClampGetWorkspaceSize, aclnnClamp>(c, "Ascend Clamp", x.get(), lo.get(), hi.get(), out.get());
    out.write(c, a.out);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
