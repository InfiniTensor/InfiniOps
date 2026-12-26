#include <infini/ops/source_provider.h>
#include <infini/ops/contracts/gemm_accumulate.h>
#include "../../reduced.h"
#include <aclnnop/aclnn_addmm.h>
#include <aclnnop/aclnn_fill_scalar.h>
#include <aclnnop/aclnn_mul.h>
#include <cstring>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::reduced;
struct Native final : sdk::Implementation<contracts::GemmAccumulate> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    const auto batches = a.y.ndim() == 3 ? a.y.size(0) : 1;
    // Transposed and interleaved views require element-wise transfers.
    const auto bounded = [batches](const Tensor &t, bool transpose) {
      return (!transpose && t.IsContiguous()) || t.size(-2) * t.size(-1) <= 1024 / batches;
    };
    return available(c, {&a.y}) && batches <= 64 &&
           (v.alpha == 0 || (available(c, {&a.a, &a.b}) &&
             bounded(a.a, v.trans_a) && bounded(a.b, v.trans_b)))
        ? Support::Yes() : Support::No("Ascend GemmAccumulate requires bounded batch transfers and stream scratch");
  }
  static Tensor matrix(const Tensor &x, std::size_t batch, bool transpose = false) {
    const auto offset = x.ndim() == 3 && x.size(0) > 1 ? batch * x.stride(0) : 0;
    const auto r = transpose ? -1 : -2, s = transpose ? -2 : -1;
    return Tensor(ascend::aclnn::at_offset(x, offset), {x.size(r), x.size(s)}, x.dtype(), x.device(),
                  {x.stride(r), x.stride(s)});
  }
  // Compact 2D weight gradients. Keep self and output disjoint: the old
  // gradient must be valid throughout Addmm, including asynchronous reads.
  static auto operand(const Tensor &t, bool transpose = false) {
    const std::int64_t rows = t.size(0), cols = t.size(1);
    const std::int64_t storage[] = {rows, cols};
    const std::int64_t shape[] = {transpose ? cols : rows, transpose ? rows : cols};
    const std::int64_t stride[] = {transpose ? 1 : cols, transpose ? cols : 1};
    std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)> desc(
        aclCreateTensor(shape, 2, ACL_FLOAT, stride, 0, ACL_FORMAT_ND, storage, 2,
                        const_cast<void *>(t.data())), aclDestroyTensor);
    if (!desc) throw std::runtime_error("Ascend gradient descriptor failed");
    return desc;
  }
  static bool direct(const Args &a, const Attrs &v) {
    if (v.alpha != 1 || v.beta != 1 || v.trans_b || a.y.ndim() != 2 ||
        a.a.ndim() != 2 || a.b.ndim() != 2) return false;
    const auto rank = a.y.size(0), k = a.b.size(0), n = a.b.size(1);
    if ((rank != 8 && rank != 16) || !a.a.IsContiguous() ||
        !a.b.IsContiguous() || !a.y.IsContiguous()) return false;
    // Keep the packed path outside the verified Addmm layouts. A different
    // GEMM tiling can change floating-point reduction order.
    if (!(k == 16 && n == 4096) &&
        !(v.trans_a && ((k == 16 && n == 2560) || (k == 64 && n == 1024) ||
                        (k == 15 && n == 2559)))) return false;
    const auto *soc = aclrtGetSocName();
    std::int32_t major, minor, patch;
    return soc && std::strcmp(soc, "Ascend910B2C") == 0 &&
           aclrtGetVersion(&major, &minor, &patch) == ACL_SUCCESS &&
           major == 1 && minor == 17 && patch == 0;
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    const auto batches = a.y.ndim() == 3 ? a.y.size(0) : 1;
    if (direct(a, v)) {
      auto lhs = operand(a.a, v.trans_a), rhs = operand(a.b), prior = operand(a.y);
      auto alpha = scalar(v.alpha, ACL_FLOAT), beta = scalar(v.beta, ACL_FLOAT);
      Buffer result(c, a.y);
      submit<aclnnAddmmGetWorkspaceSize, aclnnAddmm>(c, "Ascend GemmAccumulate",
          prior.get(), lhs.get(), rhs.get(), beta.get(), alpha.get(), result.get(), 0);
      result.write(c, a.y);
      return;
    }
    Buffer prior(c, matrix(a.y, 0)), result(c, matrix(a.y, 0));
    std::optional<Buffer> lhs, rhs;
    if (v.alpha != 0) {
      lhs.emplace(c, matrix(a.a, 0, v.trans_a));
      rhs.emplace(c, matrix(a.b, 0, v.trans_b));
    }
    auto alpha = scalar(v.alpha, ACL_FLOAT), beta = scalar(v.beta, ACL_FLOAT);
    if (v.beta == 0) {
      auto zero = scalar(0.0f, ACL_FLOAT);
      submit<aclnnInplaceFillScalarGetWorkspaceSize, aclnnInplaceFillScalar>(
          c, "Ascend GemmAccumulate zero bias", prior.get(), zero.get());
    }
    for (std::size_t i = 0; i < batches; ++i) {
      auto y = matrix(a.y, i);
      if (v.beta != 0) prior.read(c, y);
      if (v.alpha != 0) {
        if (!i || (a.a.ndim() == 3 && a.a.size(0) > 1)) lhs->read(c, matrix(a.a, i, v.trans_a));
        if (!i || (a.b.ndim() == 3 && a.b.size(0) > 1)) rhs->read(c, matrix(a.b, i, v.trans_b));
        submit<aclnnAddmmGetWorkspaceSize, aclnnAddmm>(c, "Ascend GemmAccumulate", prior.get(),
            lhs->get(), rhs->get(), beta.get(), alpha.get(), result.get(), 0);
      } else {
        submit<aclnnMulsGetWorkspaceSize, aclnnMuls>(
            c, "Ascend GemmAccumulate scale", prior.get(), beta.get(), result.get());
      }
      result.write(c, y);
    }
  }
};
} // namespace
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
