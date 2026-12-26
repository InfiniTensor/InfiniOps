#include <infini/ops/contracts/gelu_backward.h>
#include "../common/runtime.h"
#include "../common/workspace.h"
#include "guard.h"

#include <cstring>
#include <limits>
#include <optional>

namespace {
using namespace infini::ops;
namespace vendor = cambricon::cnnl;
using Gelu = contracts::GeluBackward;
constexpr auto device = Device::Type::kCambricon;
constexpr char id[] = "cambricon.cnnl.gelu_backward.high_precision";

Support supports(const Context &ctx, const Gelu::Args &a, const Gelu::Attrs &) {
  if (ctx.device.type() != device || !ctx.stream || a.input.device() != ctx.device ||
      a.grad_input.device() != ctx.device || a.grad_output.device() != ctx.device ||
      !a.input.IsContiguous() || !a.grad_output.IsContiguous() || !a.grad_input.IsContiguous() ||
      (a.input.dtype() != DataType::kBFloat16 && a.input.dtype() != DataType::kFloat32) ||
      a.input.numel() > std::size_t(std::numeric_limits<int>::max()) / sizeof(float))
    return Support::No("CNNL GELU backward requires a Cambricon queue and dense BF16 or FP32 within INT32 bytes");
  int current = -1;
  if (cnrtGetDevice(&current) != cnrtSuccess || current < 0 ||
      current != ctx.device.index())
    return Support::No("CNNL GELU backward requires the owning device to be current");
  int major = 0, minor = 0, patch = 0;
  cnnlGetLibVersion(&major, &minor, &patch);
  cnrtDeviceProp_t prop{};
  if (major != 2 || minor != 2 || patch != 14 ||
      cnrtGetDeviceProperties(&prop, current) != cnrtSuccess ||
      std::strcmp(prop.name, "MLU590-M9D") != 0)
    return Support::No("CNNL GELU backward qualified on MLU590-M9D with CNNL 2.2.14");
  return Support::Yes();
}

void check(cnnlStatus_t status, const char *operation) {
  if (status != CNNL_STATUS_SUCCESS)
    throw std::runtime_error(std::string(operation) + ": " + cnnlGetErrorString(status));
}

struct Release {
  void operator()(cnnlActivationDescriptor_t p) const noexcept {
    (void)cnnlDestroyActivationDescriptor(p);
  }
};

class Backward final : public sdk::Implementation<Gelu> {
  vendor::Handle handle_;
  vendor::Descriptor tensor_, storage_;
  std::size_t pitch_ = 0;
  std::unique_ptr<std::remove_pointer_t<cnnlActivationDescriptor_t>, Release> activation_;

public:
  Backward(const Gelu::Args &a, const Gelu::Attrs &attrs) {
    if (!a.input.numel()) return;
    handle_ = vendor::create_handle<true>();
    const std::int64_t n = a.input.numel(), stride = 1;
    // CNNL BF16 erf differs from rounding the FP32 path even at x=-0.80859375,
    // dy=1. Promote both operands. BF16 tanh uses the high precision path.
    auto type = a.input.dtype();
    if (type == DataType::kBFloat16 && !attrs.tanh_approximation) {
      storage_ = vendor::create_descriptor<true>(type, 1, &n, &stride);
      type = DataType::kFloat32;
    }
    pitch_ = (a.input.numel() * (storage_ ? sizeof(float) : a.input.element_size()) + 255) &
             ~std::size_t(255);
    tensor_ = vendor::create_descriptor<true>(type, 1, &n, &stride);
    cnnlActivationDescriptor_t raw = nullptr;
    check(cnnlCreateActivationDescriptor(&raw), "create GELU activation");
    vendor::check<true>(raw != nullptr, "null GELU activation");
    activation_.reset(raw);
    auto mode = CNNL_ACTIVATION_GELU;
    auto precision = CNNL_ACTIVATION_HIGH_PRECISION;
    bool approximate = attrs.tanh_approximation;
    check(cnnlSetActivationDescAttr(raw, CNNL_ACTIVATION_MODE, &mode, sizeof(mode)), "GELU mode");
    check(cnnlSetActivationDescAttr(raw, CNNL_ACTIVATION_PREFERENCE, &precision, sizeof(precision)),
          "GELU precision");
    check(cnnlSetActivationDescAttr(raw, CNNL_ACTIVATION_APPROXIMATE, &approximate,
                                    sizeof(approximate)), "GELU approximation");
  }

  std::size_t workspace_size_in_bytes() const override { return storage_ ? 3 * pitch_ : pitch_; }

  void execute(const Context &ctx, const Gelu::Args &a, const Gelu::Attrs &) override {
    if (!a.input.numel()) return;
    vendor::check_workspace(ctx, workspace_size_in_bytes(),
                            {&a.input, &a.grad_output, &a.grad_input});
    const auto queue = static_cast<cnrtQueue_t>(ctx.stream);
    check(cnnlSetQueue(handle_.get(), queue), "GELU backward queue");
    auto *x = static_cast<unsigned char *>(ctx.workspace);
    const void *dy = a.grad_output.data();
    void *out = const_cast<void *>(a.grad_input.data());
    void *dx = out;
    cambricon::guard_gelu_input(queue, a.input.data(), x, int(a.input.numel()),
                               a.input.dtype() == DataType::kBFloat16, bool(storage_));
    if (storage_) {
      check(cnnlCastDataType(handle_.get(), storage_.get(), dy, CNNL_CAST_BFLOAT16_TO_FLOAT,
                             tensor_.get(), x + pitch_), "GELU backward promote gradient");
      dy = x + pitch_;
      dx = x + 2 * pitch_;
    }
    check(cnnlActivationBackward(handle_.get(), activation_.get(), nullptr, nullptr, nullptr,
                                 tensor_.get(), dy, tensor_.get(), x, nullptr, tensor_.get(), dx),
          "CNNL GELU backward");
    if (storage_)
      check(cnnlCastDataType(handle_.get(), tensor_.get(), dx, CNNL_CAST_FLOAT_TO_BFLOAT16,
                             storage_.get(), out), "GELU backward store");
  }
};

struct cambricon_cnnl_gelu_backward {
  static void publish(sdk::Registry &registry);
};

void cambricon_cnnl_gelu_backward::publish(sdk::Registry &registry) {
  registry.add_variant<Gelu>({id, Gelu::hash, supports,
      [](const Context &, const Gelu::Args &a, const Gelu::Attrs &attrs) {
        return std::make_unique<Backward>(a, attrs);
      }, device});
#ifdef INFINIOPS_CAMBRICON_CNNL_GELU_BACKWARD_AUTO
  registry.install_selector<Gelu>(device,
      [](const sdk::Registry &reg, const Context &ctx, const Gelu::Args &a,
         const Gelu::Attrs &attrs, sdk::Use, std::optional<bool> capture)
          -> std::optional<sdk::Plan<Gelu>> {
        // The extra input pass and casts regress small vectorized erf calls.
        if (capture.value_or(false) || a.input.dtype() != DataType::kBFloat16 ||
            a.input.numel() < (1u << 20) || !supports(ctx, a, attrs))
          return std::nullopt;
        return reg.prepare_fixed<Gelu>(ctx, a, attrs, Policy{id});
      });
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_cnnl_gelu_backward)
