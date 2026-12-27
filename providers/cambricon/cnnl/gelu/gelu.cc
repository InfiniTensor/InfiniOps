#include <infini/ops/contracts/gelu.h>
#include "../common/runtime.h"
#include "../common/workspace.h"

#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>

namespace {
using namespace infini::ops;
namespace vendor = cambricon::cnnl;
using Gelu = contracts::Gelu;
constexpr auto device = Device::Type::kCambricon;
constexpr char id[] = "cambricon.cnnl.gelu.high_precision";

Support supports(const Context &ctx, const Gelu::Args &a, const Gelu::Attrs &) {
  if (ctx.device.type() != device || !ctx.stream || a.input.device() != ctx.device ||
      a.out.device() != ctx.device || !a.input.IsContiguous() || !a.out.IsContiguous() ||
      (a.input.dtype() != DataType::kBFloat16 && a.input.dtype() != DataType::kFloat32) ||
      a.input.numel() > std::size_t(std::numeric_limits<int>::max()) / a.input.element_size())
    return Support::No("CNNL GELU requires a Cambricon queue and dense BF16 or FP32 within INT32 bytes");
  int current = -1;
  if (cnrtGetDevice(&current) != cnrtSuccess || current < 0 ||
      static_cast<std::size_t>(current) != ctx.device.index())
    return Support::No("CNNL GELU requires the owning device to be current");
  int major = 0, minor = 0, patch = 0;
  cnnlGetLibVersion(&major, &minor, &patch);
  cnrtDeviceProp_t prop{};
  if (major != 2 || minor != 2 || patch != 14 ||
      cnrtGetDeviceProperties(&prop, current) != cnrtSuccess ||
      std::strcmp(prop.name, "MLU590-M9D") != 0)
    return Support::No("CNNL GELU qualified on MLU590-M9D with CNNL 2.2.14");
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

class Forward final : public sdk::Implementation<Gelu> {
  vendor::Handle handle_;
  vendor::Descriptor tensor_, storage_;
  std::size_t pitch_ = 0;
  std::unique_ptr<std::remove_pointer_t<cnnlActivationDescriptor_t>, Release> activation_;

public:
  Forward(const Gelu::Args &a, const Gelu::Attrs &attrs) {
    if (!a.input.numel()) return;
    handle_ = vendor::create_handle<true>();
    const std::int64_t n = a.input.numel(), stride = 1;
    // Direct BF16 tanh matches FP32 followed by BF16 rounding across all
    // encodings on this runtime. For erf use explicit FP32 intermediates.
    auto type = a.input.dtype();
    if (type == DataType::kBFloat16 && !attrs.tanh_approximation) {
      storage_ = vendor::create_descriptor<true>(type, 1, &n, &stride);
      pitch_ = (a.input.numel() * sizeof(float) + 255) & ~std::size_t(255);
      type = DataType::kFloat32;
    }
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

  std::size_t workspace_size_in_bytes() const override { return 2 * pitch_; }

  void execute(const Context &ctx, const Gelu::Args &a, const Gelu::Attrs &) override {
    if (!a.input.numel()) return;
    const void *x = a.input.data();
    void *out = const_cast<void *>(a.out.data()), *y = out;
    if (storage_)
      vendor::check_workspace(ctx, workspace_size_in_bytes(), {&a.input, &a.out});
    check(cnnlSetQueue(handle_.get(), static_cast<cnrtQueue_t>(ctx.stream)), "GELU queue");
    if (storage_) {
      check(cnnlCastDataType(handle_.get(), storage_.get(), x, CNNL_CAST_BFLOAT16_TO_FLOAT,
                             tensor_.get(), ctx.workspace), "GELU promote");
      x = ctx.workspace;
      y = static_cast<unsigned char *>(ctx.workspace) + pitch_;
    }
    check(cnnlActivationForward(handle_.get(), activation_.get(), nullptr, tensor_.get(),
                                x, nullptr, tensor_.get(), y), "CNNL GELU forward");
    if (storage_)
      check(cnnlCastDataType(handle_.get(), tensor_.get(), y, CNNL_CAST_FLOAT_TO_BFLOAT16,
                             storage_.get(), out), "GELU store");
  }
};

struct cambricon_cnnl_gelu {
  static void publish(sdk::Registry &registry);
};

void cambricon_cnnl_gelu::publish(sdk::Registry &registry) {
  registry.add_variant<Gelu>({id, Gelu::hash, supports,
      [](const Context &, const Gelu::Args &a, const Gelu::Attrs &attrs) {
        return std::make_unique<Forward>(a, attrs);
      }, device});
#if defined(INFINIOPS_CAMBRICON_CNNL_GELU_SWITCH)
  // The BANG selector accepts exactly "1". Leave unset, "0" and unknown
  // values alone. Installation is per registry, never per invocation.
  const char *route = std::getenv("INFINIOPS_CAMBRICON_ORDERED_GELU");
  if (!route || std::strcmp(route, "cnnl") != 0) return;
#endif
#if defined(INFINIOPS_CAMBRICON_CNNL_GELU_AUTO) || defined(INFINIOPS_CAMBRICON_CNNL_GELU_SWITCH)
  registry.install_selector<Gelu>(device,
      [](const sdk::Registry &reg, const Context &ctx, const Gelu::Args &a,
         const Gelu::Attrs &attrs, sdk::Use, std::optional<bool> capture)
          -> std::optional<sdk::Plan<Gelu>> {
        if (capture.value_or(false) || a.input.dtype() != DataType::kBFloat16 ||
            a.input.numel() < 4096 || !supports(ctx, a, attrs))
          return std::nullopt;
        return reg.prepare_fixed<Gelu>(ctx, a, attrs, Policy{id});
      });
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_cnnl_gelu)
