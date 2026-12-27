#include <infini/ops/contracts/sqrt.h>
#include <infini/ops/contracts/div_scalar.h>
#include <infini/ops/contracts/lerp_scalar.h>
#include <infini/ops/contracts/addcmul_scalar.h>
#include <infini/ops/contracts/addcdiv_scalar.h>

#include "../common/launch.h"
#include <aclnnop/aclnn_sqrt.h>
#include <aclnnop/aclnn_div.h>
#include <aclnnop/aclnn_lerp_scalar.h>
#include <aclnnop/aclnn_addcmul.h>
#include <aclnnop/aclnn_addcdiv.h>

#include <memory>
#include <initializer_list>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend;
using ascend::aclnn::bind;
using ascend::aclnn::check;
constexpr auto device = Device::Type::kAscend;

template <auto Query, auto Execute, typename... Args>
void submit(ascend::aclnn::EagerWorkspace &eager_, const Context &context, const char *operation, Args... args) {
  std::uint64_t bytes = 0;
  aclOpExecutor *executor = nullptr;
  check(Query(args..., &bytes, &executor), operation);
  if (!executor) throw std::runtime_error(std::string(operation) + " returned no executor");
  const auto stream = static_cast<aclrtStream>(context.stream);
  auto *workspace = eager_.get(context, bytes);
  check(Execute(workspace, bytes, executor, stream), operation);
}

bool eligible(const Context &context, std::initializer_list<const Tensor *> tensors) {
  int ordinal = -1;
  if (!context.stream || context.device.type() != device || aclrtGetDevice(&ordinal) != ACL_SUCCESS ||
      ordinal != context.device.index()) return false;
  for (const auto *tensor : tensors)
    if (tensor->device() != context.device || tensor->dtype() != DataType::kFloat32 || !tensor->IsContiguous())
      return false;
  return true;
}

class Scalar {
public:
  explicit Scalar(double value) : value_(value), scalar_(aclCreateScalar(&value_, ACL_DOUBLE), aclDestroyScalar) {
    if (!scalar_) throw std::runtime_error("Ascend ACLNN could not create scalar descriptor");
  }
  const aclScalar *get() const { return scalar_.get(); }
private:
  double value_;
  std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> scalar_;
};

class SqrtPlan final : public sdk::Implementation<contracts::Sqrt> {
  ascend::aclnn::EagerWorkspace eager_;
public:
  explicit SqrtPlan(const contracts::Sqrt::Args &a) : input_(a.input), out_(a.out) {}
  void execute(const Context &c, const contracts::Sqrt::Args &a, const contracts::Sqrt::Attrs &) override {
    if (a.out.numel()) submit<aclnnSqrtGetWorkspaceSize, aclnnSqrt>(eager_, c, "ACLNN Sqrt", bind(input_, a.input), bind(out_, a.out));
  }
private:
  AclTensorCache input_, out_;
};

class DivPlan final : public sdk::Implementation<contracts::DivScalar> {
  ascend::aclnn::EagerWorkspace eager_;
public:
  DivPlan(const contracts::DivScalar::Args &a, const contracts::DivScalar::Attrs &attrs)
      : input_(a.input), out_(a.out), divisor_(attrs.divisor) {}
  void execute(const Context &c, const contracts::DivScalar::Args &a, const contracts::DivScalar::Attrs &) override {
    if (a.out.numel()) submit<aclnnDivsGetWorkspaceSize, aclnnDivs>(eager_, c, "ACLNN Divs", bind(input_, a.input), divisor_.get(), bind(out_, a.out));
  }
private:
  AclTensorCache input_, out_;
  Scalar divisor_;
};

class LerpPlan final : public sdk::Implementation<contracts::LerpScalar> {
  ascend::aclnn::EagerWorkspace eager_;
public:
  LerpPlan(const contracts::LerpScalar::Args &a, const contracts::LerpScalar::Attrs &attrs)
      : input_(a.input), end_(a.end), out_(a.out), weight_(attrs.weight) {}
  void execute(const Context &c, const contracts::LerpScalar::Args &a, const contracts::LerpScalar::Attrs &) override {
    if (!a.out.numel()) return;
    if (a.input.data() == a.out.data())
      submit<aclnnInplaceLerpsGetWorkspaceSize, aclnnInplaceLerps>(eager_, c, "ACLNN InplaceLerps", bind(out_, a.out), bind(end_, a.end), weight_.get());
    else
      submit<aclnnLerpsGetWorkspaceSize, aclnnLerps>(eager_, c, "ACLNN Lerps", bind(input_, a.input), bind(end_, a.end), weight_.get(), bind(out_, a.out));
  }
private:
  AclTensorCache input_, end_, out_;
  Scalar weight_;
};

template <class Contract, bool Divide>
class TernaryPlan final : public sdk::Implementation<Contract> {
  ascend::aclnn::EagerWorkspace eager_;
public:
  TernaryPlan(const typename Contract::Args &a, const typename Contract::Attrs &attrs)
      : input_(a.input), left_(a.left), right_(a.right), out_(a.out), value_(attrs.value) {}
  void execute(const Context &c, const typename Contract::Args &a, const typename Contract::Attrs &) override {
    if (!a.out.numel()) return;
    if constexpr (Divide) {
      if (a.input.data() == a.out.data())
        submit<aclnnInplaceAddcdivGetWorkspaceSize, aclnnInplaceAddcdiv>(eager_, c, "ACLNN InplaceAddcdiv", bind(out_, a.out), bind(left_, a.left), bind(right_, a.right), value_.get());
      else
        submit<aclnnAddcdivGetWorkspaceSize, aclnnAddcdiv>(eager_, c, "ACLNN Addcdiv", bind(input_, a.input), bind(left_, a.left), bind(right_, a.right), value_.get(), bind(out_, a.out));
    } else {
      if (a.input.data() == a.out.data())
        submit<aclnnInplaceAddcmulGetWorkspaceSize, aclnnInplaceAddcmul>(eager_, c, "ACLNN InplaceAddcmul", bind(out_, a.out), bind(left_, a.left), bind(right_, a.right), value_.get());
      else
        submit<aclnnAddcmulGetWorkspaceSize, aclnnAddcmul>(eager_, c, "ACLNN Addcmul", bind(input_, a.input), bind(left_, a.left), bind(right_, a.right), value_.get(), bind(out_, a.out));
    }
  }
private:
  AclTensorCache input_, left_, right_, out_;
  Scalar value_;
};

template <class Contract, class Eligible, class Prepare>
void add(sdk::Registry &registry, const char *name, Eligible eligible_fn, Prepare prepare) {
  const auto id = std::string(name) + ':' + Contract::hash;
  registry.add<Contract>({id, Contract::hash, eligible_fn, prepare, device});
  registry.set_default<Contract>(device, id);
}

struct ascend_aclnn_optimizer_pointwise final {
  static void publish(sdk::Registry &r);
};

void ascend_aclnn_optimizer_pointwise::publish(sdk::Registry &r) {
  auto unsupported = [] { return Support::No("Ascend ACLNN optimizer pointwise requires contiguous FP32 tensors on the active device stream"); };
  add<contracts::Sqrt>(r, "ascend.aclnn.sqrt",
      [=](const Context &c, const auto &a, const auto &) { return eligible(c, {&a.input, &a.out}) ? Support::Yes() : unsupported(); },
      [](const Context &, const auto &a, const auto &) { return std::make_unique<SqrtPlan>(a); });
  add<contracts::DivScalar>(r, "ascend.aclnn.div_scalar",
      [=](const Context &c, const auto &a, const auto &) { return eligible(c, {&a.input, &a.out}) ? Support::Yes() : unsupported(); },
      [](const Context &, const auto &a, const auto &attrs) { return std::make_unique<DivPlan>(a, attrs); });
  add<contracts::LerpScalar>(r, "ascend.aclnn.lerp_scalar",
      [=](const Context &c, const auto &a, const auto &) { return eligible(c, {&a.input, &a.end, &a.out}) ? Support::Yes() : unsupported(); },
      [](const Context &, const auto &a, const auto &attrs) { return std::make_unique<LerpPlan>(a, attrs); });
  add<contracts::AddcmulScalar>(r, "ascend.aclnn.addcmul_scalar",
      [=](const Context &c, const auto &a, const auto &) { return eligible(c, {&a.input, &a.left, &a.right, &a.out}) ? Support::Yes() : unsupported(); },
      [](const Context &, const auto &a, const auto &attrs) { return std::make_unique<TernaryPlan<contracts::AddcmulScalar, false>>(a, attrs); });
  add<contracts::AddcdivScalar>(r, "ascend.aclnn.addcdiv_scalar",
      [=](const Context &c, const auto &a, const auto &) { return eligible(c, {&a.input, &a.left, &a.right, &a.out}) ? Support::Yes() : unsupported(); },
      [](const Context &, const auto &a, const auto &attrs) { return std::make_unique<TernaryPlan<contracts::AddcdivScalar, true>>(a, attrs); });
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_optimizer_pointwise)
