#pragma once
#include "state.h"
#include <aclnnop/aclnn_add.h>
#include <aclnnop/aclnn_addcdiv.h>
#include <aclnnop/aclnn_addcmul.h>
#include <aclnnop/aclnn_cast.h>
#include <aclnnop/aclnn_div.h>
#include <aclnnop/aclnn_lerp_scalar.h>
#include <aclnnop/aclnn_mul.h>
#include <aclnnop/aclnn_sqrt.h>

namespace adam_test::reference {
using Descriptor = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
using Scalar = std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)>;

inline Descriptor tensor(void *data, int64_t n, aclDataType dtype = ACL_FLOAT) {
  const int64_t stride = 1;
  Descriptor t(aclCreateTensor(&n, 1, dtype, &stride, 0, ACL_FORMAT_ND, &n, 1, data),
               aclDestroyTensor);
  require(bool(t), "create reference tensor");
  return t;
}

inline Scalar scalar(double v) {
  Scalar s(aclCreateScalar(&v, ACL_DOUBLE), aclDestroyScalar);
  require(bool(s), "create reference scalar");
  return s;
}

template<auto Query, auto Execute, class... Args>
void submit(const Context &ctx, Args... args) {
  uint64_t bytes = 0;
  aclOpExecutor *executor = nullptr;
  require(Query(args..., &bytes, &executor) == ACL_SUCCESS && executor, "ACLNN reference query");
  Array<uint8_t> workspace(bytes);
  require(Execute(workspace.at(0), bytes, executor, ctx.stream) == ACL_SUCCESS, "ACLNN reference");
  sync(ctx);
}

// Replay the scalar optimizer used by Masters. Known starting counters let
// the oracle prepare double coefficients independently of the device steps.
inline void update(const Context &ctx, State &s, const Adam::Attrs &attrs) {
  const size_t n = s.sizes.front();
  Array<float> x(n), y(n);
  auto temp = tensor(x.at(0), n), denom = tensor(y.at(0), n);
  auto one = scalar(1.), decay = scalar(1. - attrs.lr * attrs.wd);
  auto alpha = scalar(1. - attrs.beta1), beta = scalar(attrs.beta2);
  auto gamma = scalar(1. - attrs.beta2), eps = scalar(attrs.eps);
  for (size_t j = 0; j < s.sizes.size(); ++j) {
    require(n == s.sizes[j], "equal reference lengths");
    const auto t = ++s.t.host[j];
    auto rate = scalar(-attrs.lr / (1. - std::pow(attrs.beta1, t)));
    auto scale = scalar(std::sqrt(1. - std::pow(attrs.beta2, t)));
    auto grad = tensor(s.g.at(n * j), n, ACL_BF16), param = tensor(s.p.at(n * j), n, ACL_BF16);
    auto w = tensor(s.w.at(n * j), n), m = tensor(s.m.at(n * j), n), v = tensor(s.v.at(n * j), n);
    submit<aclnnCastGetWorkspaceSize, aclnnCast>(ctx, grad.get(), ACL_FLOAT, temp.get());
    submit<aclnnInplaceMulsGetWorkspaceSize, aclnnInplaceMuls>(ctx, w.get(), decay.get());
    submit<aclnnInplaceLerpsGetWorkspaceSize, aclnnInplaceLerps>(ctx, m.get(), temp.get(), alpha.get());
    submit<aclnnInplaceMulsGetWorkspaceSize, aclnnInplaceMuls>(ctx, v.get(), beta.get());
    submit<aclnnInplaceAddcmulGetWorkspaceSize, aclnnInplaceAddcmul>(
        ctx, v.get(), temp.get(), temp.get(), gamma.get());
    submit<aclnnSqrtGetWorkspaceSize, aclnnSqrt>(ctx, v.get(), denom.get());
    submit<aclnnDivsGetWorkspaceSize, aclnnDivs>(ctx, denom.get(), scale.get(), temp.get());
    submit<aclnnInplaceAddsGetWorkspaceSize, aclnnInplaceAdds>(ctx, temp.get(), eps.get(), one.get());
    submit<aclnnInplaceAddcdivGetWorkspaceSize, aclnnInplaceAddcdiv>(
        ctx, w.get(), m.get(), temp.get(), rate.get());
    submit<aclnnCastGetWorkspaceSize, aclnnCast>(ctx, w.get(), ACL_BF16, param.get());
  }
  s.w.read();
  s.m.read();
  s.v.read();
  s.p.read();
}
} // namespace adam_test::reference
