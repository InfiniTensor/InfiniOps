#include "../common/capture.h"
#include "../common/workspace.h"
#include <algorithm>
#include <infini/ops/contracts/silu_and_mul_staged_v2.h>
#include <limits>
#include <stdexcept>
using namespace infini::ops;
namespace cnnl = infini::ops::cambricon::cnnl;
using Contract = contracts::SiluAndMulStagedV2;
namespace {
constexpr auto device = Device::Type::kCambricon;
void check(cnnlStatus_t s, const char *m) {
  cnnl::check<true>(s == CNNL_STATUS_SUCCESS, m);
}
bool valid(const Context &c, const Contract::Args &a) {
  int current = -1;
  return c.device.type() == device && c.stream &&
         cnrtGetDevice(&current) == cnrtSuccess && current >= 0 &&
         size_t(current) == c.device.index() && a.input.device() == c.device &&
         a.out.device() == c.device && a.input.dtype() == a.out.dtype() &&
         (a.out.dtype() == DataType::kBFloat16 || a.out.dtype() == DataType::kFloat16 ||
          a.out.dtype() == DataType::kFloat32) && a.input.ndim() == 2 &&
         a.out.ndim() == 2 && a.input.IsContiguous() && a.out.IsContiguous() &&
         a.input.size(0) == a.out.size(0) &&
         a.out.size(1) <= std::numeric_limits<int>::max() / 2 &&
         a.input.size(1) == 2 * a.out.size(1) &&
         a.out.size(0) <= std::numeric_limits<int>::max() &&
         a.out.numel() <= std::numeric_limits<int>::max() / 2;
}
struct ActFree {
  void operator()(cnnlActivationDescriptor_t x) const {
    if (x)
      cnnlDestroyActivationDescriptor(x);
  }
};
struct OpFree {
  void operator()(cnnlOpTensorDescriptor_t x) const {
    if (x)
      cnnlDestroyOpTensorDescriptor(x);
  }
};
class Plan final : public sdk::Kernel<Contract> {
  bool capture_qualified_ = false, failed_ = false;
  void *stream_;
  size_t ordinal_;
  TensorMetadata input_, output_;
  cnnl::Handle h_;
  cnnl::Descriptor packed_, dense_;
  std::unique_ptr<std::remove_pointer_t<cnnlActivationDescriptor_t>, ActFree>
      act_;
  std::unique_ptr<std::remove_pointer_t<cnnlOpTensorDescriptor_t>, OpFree> op_;
  size_t middle_ = 0, scratch_ = 0;

public:
  Plan(const Context &c, const Contract::Args &a)
      : stream_(c.stream), ordinal_(c.device.index()), input_(a.input),
        output_(a.out) {
    if (!a.out.numel())
      return;
    int64_t shape[2] = {int64_t(a.out.size(0)), int64_t(a.out.size(1))},
            ps[2] = {2 * shape[1], 1}, ds[2] = {shape[1], 1};
    h_ = cnnl::create_handle<true>();
    packed_ = cnnl::create_descriptor<true>(a.out.dtype(), 2, shape, ps);
    dense_ = cnnl::create_descriptor<true>(a.out.dtype(), 2, shape, ds);
    cnnlActivationDescriptor_t act = nullptr;
    check(cnnlCreateActivationDescriptor(&act), "activation create");
    act_.reset(act);
    cnnlActivationMode_t mode = CNNL_ACTIVATION_SILU;
    cnnlActivationPreference_t prec = CNNL_ACTIVATION_HIGH_PRECISION;
    bool efficient = false;
    check(cnnlSetActivationDescAttr(act_.get(), CNNL_ACTIVATION_MODE, &mode,
                                    sizeof(mode)),
          "activation mode");
    check(cnnlSetActivationDescAttr(act_.get(), CNNL_ACTIVATION_PREFERENCE,
                                    &prec, sizeof(prec)),
          "activation precision");
    check(cnnlSetActivationDescAttr(act_.get(), CNNL_ACTIVATION_EFFICIENT,
                                    &efficient, sizeof(efficient)),
          "activation efficient");
    cnnlOpTensorDescriptor_t op = nullptr;
    check(cnnlCreateOpTensorDescriptor(&op), "multiply create");
    op_.reset(op);
    check(cnnlSetOpTensorDescriptor(op_.get(), CNNL_OP_TENSOR_MUL,
                                    CNNL_DTYPE_FLOAT, CNNL_PROPAGATE_NAN),
          "multiply descriptor");
    check(cnnlSetQueue(h_.get(), static_cast<cnrtQueue_t>(stream_)),
          "queue bind");
    size_t aw = 0, mw = 0;
    check(cnnlGetActivationForwardWorkspaceSize(
              h_.get(), act_.get(), packed_.get(), dense_.get(), &aw),
          "activation workspace");
    check(cnnlGetOpTensorWorkspaceSize(h_.get(), dense_.get(), packed_.get(),
                                       dense_.get(), &mw),
          "multiply workspace");
    middle_ = (a.out.numel() * a.out.element_size() + 255) & ~size_t(255);
    scratch_ = std::max(aw, mw);
    if (scratch_ > std::numeric_limits<size_t>::max() - middle_)
      throw std::overflow_error("workspace overflow");
    capture_qualified_ = cnnl::task_topo::packed_activation(c, a.out);
  }
  size_t workspace_size_in_bytes() const override { return middle_ + scratch_; }
  bool capture_safe() const override { return capture_qualified_ && !failed_; }
  Support binding_support(const Context &c) const override {
    if (c.stream != stream_ || c.device.index() != ordinal_)
      return Support::No("staged SiLU requires its prepared queue and device");
    return Support::Yes();
  }
  void execute(const Context &c, const Contract::Args &a,
               const Contract::Attrs &) override {
    if (failed_)
      throw std::runtime_error("staged SiLU plan failed in a previous submission");
    if (!valid(c, a) || c.stream != stream_ || c.device.index() != ordinal_ ||
        !(input_ == TensorMetadata(a.input)) ||
        !(output_ == TensorMetadata(a.out)))
      throw std::invalid_argument("staged SiLU context or metadata changed");
    if (!a.out.numel())
      return;
    cnnl::check_workspace(c, workspace_size_in_bytes(), {&a.input, &a.out});
    // The storage-dtype intermediate owns the aligned prefix. Both CNNL calls reuse only
    // the disjoint scratch tail on the same stream. The bridge submit_plan path
    // retires this plan after stream completion, retaining its descriptors.
    auto *mid = static_cast<char *>(c.workspace);
    auto *ws = scratch_ ? mid + middle_ : nullptr;
    auto *v = static_cast<const char *>(a.input.data()) +
              a.out.size(1) * a.input.element_size();
    constexpr float one = 1, zero = 0;
    // Never reuse a partially submitted two-kernel plan.
    failed_ = true;
    check(cnnlSetQueue(h_.get(), static_cast<cnrtQueue_t>(stream_)),
          "queue bind");
    check(cnnlActivationForward_v2(h_.get(), act_.get(), &one, packed_.get(),
                                   a.input.data(), ws, scratch_, &zero,
                                   dense_.get(), mid),
          "staged activation");
    check(cnnlOpTensor(h_.get(), op_.get(), &one, dense_.get(), mid, &one,
                       packed_.get(), v, ws, scratch_, &zero, dense_.get(),
                       const_cast<void *>(a.out.data())),
          "staged multiply");
    failed_ = false;
  }
};
void reg(sdk::Registry &r) {
  const std::string id = "cambricon.cnnl.silu_and_mul_staged.v2";
  r.add<Contract>(
      {id, Contract::hash,
       [](const Context &c, const Contract::Args &a, const Contract::Attrs &) {
         return valid(c, a) ? Support::Yes()
                            : Support::No("requires BF16/FP16/FP32 contiguous rank-two "
                                          "views and owning stream");
       },
       [](const Context &c, const Contract::Args &a, const Contract::Attrs &) {
         return std::make_unique<Plan>(c, a);
       },
       device});
  r.set_default<Contract>(device, id);
}
} // namespace
INFINIOPS_REGISTER_PROVIDER_SET(cambricon_cnnl_silu_and_mul_staged_v2, reg)
