#include <infini/ops/contracts/div_tensor.h>
#include "../common/runtime.h"
#include "../common/workspace.h"
#ifdef INFINIOPS_CAMBRICON_INPLACE_DIV
#include "inplace.h"
#endif

#include <limits>
#include <vector>

namespace {
using namespace infini::ops;
using namespace cambricon;
using Contract = contracts::DivTensor;
constexpr auto device = Device::Type::kCambricon;

struct DeleteDiv {
  void operator()(cnnlDivDescriptor_t value) const noexcept {
    if (value) cnnlDestroyDivDescriptor(value);
  }
};
using DivDescriptor = std::unique_ptr<std::remove_pointer_t<cnnlDivDescriptor_t>, DeleteDiv>;

cnnl::Descriptor descriptor(const Tensor &t) {
  // CNNL descriptors require a positive rank. A dense scalar and a single
  // element vector are identical for pointwise division and broadcasting.
  if (!t.ndim()) {
    const int64_t one = 1;
    return cnnl::create_descriptor<true>(t.dtype(), 1, &one, &one);
  }
  const std::vector<int64_t> shape(t.shape().begin(), t.shape().end());
  const std::vector<int64_t> strides(t.strides().begin(), t.strides().end());
  return cnnl::create_descriptor<true>(t.dtype(), static_cast<int>(t.ndim()), shape.data(), strides.data());
}

class DivPlan final : public sdk::Implementation<Contract> {
public:
  explicit DivPlan(const Contract::Args &a)
      : handle_(cnnl::create_handle<true>()), lhs_(descriptor(a.input)),
        rhs_(descriptor(a.other)), output_(descriptor(a.out)) {
    cnnlDivDescriptor_t raw = nullptr;
    const auto status = cnnlCreateDivDescriptor(&raw);
    cnnl::check<true>(status == CNNL_STATUS_SUCCESS && raw != nullptr,
                      "cnnlCreateDivDescriptor");
    div_.reset(raw);
    auto mode = CNNL_DIV_TRUE;
    auto precision = CNNL_COMPUTATION_HIGH_PRECISION;
    cnnl::check<true>(cnnlSetDivDescAttr(raw, CNNL_DIV_MODE, &mode, sizeof(mode)) ==
                          CNNL_STATUS_SUCCESS, "CNNL_DIV_MODE");
    cnnl::check<true>(cnnlSetDivDescAttr(raw, CNNL_DIV_PREFERENCE, &precision, sizeof(precision)) ==
                          CNNL_STATUS_SUCCESS, "CNNL_DIV_PREFERENCE");
    cnnl::check<true>(cnnlGetDivWorkspaceSize_v2(handle_.get(), raw, lhs_.get(), rhs_.get(),
                                                 output_.get(), &scratch_) == CNNL_STATUS_SUCCESS,
                      "cnnlGetDivWorkspaceSize_v2");
#ifdef INFINIOPS_CAMBRICON_INPLACE_DIV
    const auto n = a.out.numel();
    int isa = 0;
    if (n >= (1u << 20) &&
        cnrtDeviceGetAttribute(&isa, cnrtAttrISAVersion, a.out.device().index()) == cnrtSuccess &&
        isa == 592) {
      // Equal element counts imply linear indexing under the validated
      // broadcast and contiguity rules. A singleton cannot alias a large output.
      if (a.input.numel() == n && (a.other.numel() == 1 || a.other.numel() == n)) {
        inplace_ = Inplace::Direct;
        total_ = scratch_; // Disjoint bindings still need CNNL scratch.
        return;
      }
      inplace_ = Inplace::TiledCopy;
    }
#endif
    // Addresses can change at execution. Reserve aligned output staging even
    // if the tensors passed to prepare happen to be disjoint.
    constexpr std::size_t alignment = 256;
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    if (scratch_ > max - (alignment - 1)) throw std::overflow_error("CNNL Div scratch");
    offset_ = (scratch_ + alignment - 1) & ~(alignment - 1);
    if (a.out.numel() > (max - offset_) / sizeof(float))
      throw std::overflow_error("CNNL Div output");
    total_ = offset_ + a.out.numel() * sizeof(float);
  }

  bool capture_safe() const override { return false; }
  std::size_t workspace_size_in_bytes() const override { return total_; }

  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) override {
    cnnl::check_workspace(ctx, total_, {&a.input, &a.other, &a.out});
    auto queue = static_cast<cnrtQueue_t>(ctx.stream);
    void *out = const_cast<void *>(a.out.data());
    const bool alias = out == a.input.data() || out == a.other.data();
#ifdef INFINIOPS_CAMBRICON_INPLACE_DIV
    if (inplace_ == Inplace::Direct && alias) {
      launch_inplace_div(queue, static_cast<const float *>(a.input.data()),
                         static_cast<const float *>(a.other.data()), static_cast<float *>(out),
                         static_cast<int>(a.out.numel()), a.other.numel() == 1);
      return;
    }
#endif
    cnnl::check<true>(cnnlSetQueue(handle_.get(), queue) == CNNL_STATUS_SUCCESS, "cnnlSetQueue");
    void *target = alias ? static_cast<char *>(ctx.workspace) + offset_ : out;
    cnnl::check<true>(cnnlDiv_v3(handle_.get(), div_.get(), lhs_.get(), a.input.data(),
                                  rhs_.get(), a.other.data(), scratch_ ? ctx.workspace : nullptr, scratch_,
                                  output_.get(), target) == CNNL_STATUS_SUCCESS, "cnnlDiv_v3");
    if (!alias) return;
#ifdef INFINIOPS_CAMBRICON_INPLACE_DIV
    if (inplace_ == Inplace::TiledCopy) {
      copy_div_result(queue, static_cast<const float *>(target), static_cast<float *>(out),
                      static_cast<int>(a.out.numel()));
      return;
    }
#endif
    cnnl::check<true>(cnrtMemcpyAsync(out, target, total_ - offset_, queue, cnrtMemcpyDevToDev) ==
                          cnrtSuccess, "CNNL Div result copy");
  }

private:
#ifdef INFINIOPS_CAMBRICON_INPLACE_DIV
  enum class Inplace { Staged, Direct, TiledCopy };
  Inplace inplace_ = Inplace::Staged;
#endif
  cnnl::Handle handle_;
  cnnl::Descriptor lhs_, rhs_, output_;
  DivDescriptor div_;
  std::size_t scratch_{}, offset_{}, total_{};
};

Support supports_div(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) {
  int ordinal = -1;
  if (cnrtGetDevice(&ordinal) != cnrtSuccess || ordinal != ctx.device.index())
    return Support::No("CNNL Div requires the current device");
  for (const auto *t : {&a.input, &a.other, &a.out}) {
    std::size_t n = 0;
    if (t->dtype() != DataType::kFloat32 || !t->IsContiguous() ||
        t->ndim() > 4 || !rules::unary_detail::element_count(*t, n) || !n ||
        n > std::numeric_limits<int>::max())
      return Support::No("CNNL Div requires nonempty contiguous FP32 rank 0-4 with int32 indexing");
  }
  return Support::Yes();
}

struct cambricon_cnnl_div_tensor final {
  static void publish(sdk::Registry &registry);
};

void cambricon_cnnl_div_tensor::publish(sdk::Registry &registry) {
  const auto id = std::string("cambricon.cnnl.div_tensor:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports_div,
    [](const Context &, const Contract::Args &a, const Contract::Attrs &) {
      return std::make_unique<DivPlan>(a);
    }, device});
  registry.set_default<Contract>(device, id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, cambricon_cnnl_div_tensor)
