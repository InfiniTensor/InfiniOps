#include <infini/ops/contracts/mul_integer.h>
#include "../common/runtime.h"
#include "../common/workspace.h"

#include <algorithm>
#include <limits>
#include <mutex>
#include <vector>

namespace {
using namespace infini::ops;
namespace vendor = cambricon::cnnl;
using Contract = contracts::MulInteger;
constexpr auto device = Device::Type::kCambricon;

struct DeleteOp {
  void operator()(cnnlOpTensorDescriptor_t op) const noexcept {
    (void)cnnlDestroyOpTensorDescriptor(op);
  }
};
using Op = std::unique_ptr<std::remove_pointer_t<cnnlOpTensorDescriptor_t>, DeleteOp>;

vendor::Descriptor descriptor(const Tensor &t, std::size_t rank) {
  std::vector<std::int64_t> shape(rank, 1), strides(rank, 1);
  std::copy(t.shape().begin(), t.shape().end(), shape.end() - t.ndim());
  std::copy(t.strides().begin(), t.strides().end(), strides.end() - t.ndim());
  return vendor::create_descriptor<true>(t.dtype(), static_cast<int>(rank),
                                         shape.data(), strides.data());
}

class MulPlan final : public sdk::Implementation<Contract> {
public:
  explicit MulPlan(const Contract::Args &a)
      : handle_(vendor::create_handle<true>()),
        lhs_(descriptor(a.input, std::max<std::size_t>(1, a.out.ndim()))),
        rhs_(descriptor(a.other, std::max<std::size_t>(1, a.out.ndim()))),
        out_(descriptor(a.out, std::max<std::size_t>(1, a.out.ndim()))) {
    cnnlOpTensorDescriptor_t raw = nullptr;
    const auto status = cnnlCreateOpTensorDescriptor(&raw);
    vendor::check<true>(status == CNNL_STATUS_SUCCESS && raw, "cnnlCreateOpTensorDescriptor");
    op_.reset(raw);
    vendor::check<true>(cnnlSetOpTensorDescriptor(raw, CNNL_OP_TENSOR_MUL,
                                                vendor::data_type(a.out.dtype()),
                                                CNNL_NOT_PROPAGATE_NAN) == CNNL_STATUS_SUCCESS,
                        "cnnlSetOpTensorDescriptor");
    vendor::check<true>(cnnlGetOpTensorWorkspaceSize(handle_.get(), lhs_.get(), rhs_.get(),
                                                   out_.get(), &scratch_) == CNNL_STATUS_SUCCESS,
                        "cnnlGetOpTensorWorkspaceSize");
  }

  bool capture_safe() const override { return false; }
  std::size_t workspace_size_in_bytes() const override { return scratch_; }

  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) override {
    vendor::check_workspace(ctx, scratch_, {&a.input, &a.other, &a.out});
    std::lock_guard<std::mutex> lock(submission_);
    vendor::check<true>(cnnlSetQueue(handle_.get(), static_cast<cnrtQueue_t>(ctx.stream)) ==
                            CNNL_STATUS_SUCCESS, "cnnlSetQueue");
    if (a.out.dtype() == DataType::kInt64)
      multiply<std::int64_t>(ctx, a);
    else
      multiply<std::int32_t>(ctx, a);
  }

private:
  template <class T> void multiply(const Context &ctx, const Contract::Args &a) {
    const T one = 1, zero = 0;
    vendor::check<true>(cnnlOpTensor(handle_.get(), op_.get(), &one, lhs_.get(), a.input.data(),
                                     &one, rhs_.get(), a.other.data(),
                                     scratch_ ? ctx.workspace : nullptr, scratch_, &zero,
                                     out_.get(), const_cast<void *>(a.out.data())) ==
                            CNNL_STATUS_SUCCESS, "cnnlOpTensor integer multiply");
  }

  vendor::Handle handle_;
  vendor::Descriptor lhs_, rhs_, out_;
  Op op_;
  std::size_t scratch_ = 0;
  std::mutex submission_;
};

Support supports_mul(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) {
  int ordinal = -1;
  if (!ctx.stream || cnrtGetDevice(&ordinal) != cnrtSuccess || ordinal != ctx.device.index())
    return Support::No("CNNL MulInteger requires the current device and an explicit stream");
  for (const auto *t : {&a.input, &a.other, &a.out}) {
    std::size_t n = 0;
    if (!t->IsContiguous() || t->ndim() > CNNL_DIM_MAX ||
        !rules::unary_detail::element_count(*t, n) || !n ||
        n > std::numeric_limits<int>::max())
      return Support::No("CNNL MulInteger requires nonempty contiguous tensors with int32 indexing");
  }
  return Support::Yes();
}

struct cambricon_cnnl_mul_integer final {
  static void publish(sdk::Registry &registry);
};

void cambricon_cnnl_mul_integer::publish(sdk::Registry &registry) {
  const auto id = std::string("cambricon.cnnl.mul_integer:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports_mul,
    [](const Context &, const Contract::Args &a, const Contract::Attrs &) {
      return std::make_unique<MulPlan>(a);
    }, device});
  registry.set_default<Contract>(device, id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, cambricon_cnnl_mul_integer)
