#include <infini/ops/contracts/layer_norm_training.h>
#include "../common/runtime.h"
#include "../common/workspace.h"

#include <climits>
#include <cstring>
#include <optional>

namespace {
using namespace infini::ops;
namespace vendor = cambricon::cnnl;
using LN = contracts::LayerNormTraining;
constexpr auto device = Device::Type::kCambricon;
constexpr char id[] = "cambricon.cnnl.layer_norm_training.two_pass";

Support supports(const Context &ctx, const LN::Args &a, const LN::Attrs &attrs) {
  // Rank, dense layout, optional affine vectors and FP32 statistics are checked by v1.
  if (ctx.device.type() != device || !ctx.stream || a.input.device() != ctx.device ||
      a.input.dtype() != DataType::kBFloat16 || a.input.numel() > INT_MAX / 4 ||
      a.input.size(-1) > 8192 || attrs.eps <= 0)
    return Support::No("CNNL LayerNormTraining requires dense BF16 rows and positive epsilon");
  int current = -1;
  if (cnrtGetDevice(&current) != cnrtSuccess || current < 0 ||
      static_cast<std::size_t>(current) != ctx.device.index())
    return Support::No("CNNL LayerNormTraining requires the owning current device");
  int major, minor, patch;
  cnnlGetLibVersion(&major, &minor, &patch);
  cnrtDeviceProp_t prop{};
  if (major != 2 || minor != 2 || patch != 14 ||
      cnrtGetDeviceProperties(&prop, current) != cnrtSuccess ||
      std::strcmp(prop.name, "MLU590-M9D") != 0)
    return Support::No("CNNL LayerNormTraining qualified on MLU590-M9D with CNNL 2.2.14");
  return Support::Yes();
}

void check(cnnlStatus_t status, const char *name) {
  if (status != CNNL_STATUS_SUCCESS)
    throw std::runtime_error(std::string(name) + ": " + cnnlGetErrorString(status));
}

struct Destroy {
  void operator()(cnnlNormDescriptor_t p) const noexcept { (void)cnnlDestroyNormDesc(p); }
};

class Forward final : public sdk::Implementation<LN> {
  vendor::Handle handle_ = vendor::create_handle<true>();
  vendor::Descriptor x_, affine_, stats_;
  std::unique_ptr<std::remove_pointer_t<cnnlNormDescriptor_t>, Destroy> norm_;
  std::size_t bytes_ = 0;

public:
  explicit Forward(const LN::Args &a) {
    const std::int64_t dims[] = {static_cast<std::int64_t>(a.mean.numel()),
                                 static_cast<std::int64_t>(a.input.size(-1))};
    const std::int64_t strides[] = {dims[1], 1};
    x_ = vendor::create_descriptor<true>(a.input.dtype(), 2, dims, strides);
    affine_ = vendor::create_descriptor<true>(a.input.dtype(), 1, dims + 1, strides + 1);
    // Keep [rows] FP32 mean and inverse stddev directly consumable by backward_v3.
    stats_ = vendor::create_descriptor<true>(DataType::kFloat32, 1, dims, strides + 1);
    cnnlNormDescriptor_t raw = nullptr;
    check(cnnlCreateNormDesc(&raw), "cnnlCreateNormDesc");
    norm_.reset(raw);
    const bool reduced = false;
    const auto mode = CNNL_VARIANCE_TWO_PASS;
    check(cnnlSetNormDescAttr(raw, CNNL_NORM_DESC_ALLOW_REDUCED_PRECISION,
                              &reduced, sizeof(reduced)), "LayerNorm precision");
    check(cnnlSetNormDescAttr(raw, CNNL_NORM_DESC_COMPUTATION_MODE, &mode, sizeof(mode)),
          "LayerNorm two-pass variance");
    check(cnnlGetLayerNormOpWorkspaceSize(handle_.get(), 1, x_.get(), &bytes_),
          "cnnlGetLayerNormOpWorkspaceSize");
  }

  std::size_t workspace_size_in_bytes() const override { return bytes_; }

  void execute(const Context &ctx, const LN::Args &a, const LN::Attrs &attrs) override {
    vendor::check_workspace(ctx, bytes_, {&a.input, a.weight ? &*a.weight : nullptr,
        a.bias ? &*a.bias : nullptr, &a.out, &a.mean, &a.rstd});
    check(cnnlSetQueue(handle_.get(), static_cast<cnrtQueue_t>(ctx.stream)), "cnnlSetQueue");
    check(cnnlLayerNormForward_v2(handle_.get(), norm_.get(), x_.get(), a.input.data(), 1,
        affine_.get(), a.weight ? a.weight->data() : nullptr, a.bias ? a.bias->data() : nullptr,
        static_cast<float>(attrs.eps), bytes_ ? ctx.workspace : nullptr, bytes_, x_.get(),
        const_cast<void *>(a.out.data()), stats_.get(), const_cast<void *>(a.mean.data()),
        const_cast<void *>(a.rstd.data())), "cnnlLayerNormForward_v2");
  }
};

struct cambricon_cnnl_layer_norm_training {
  static void publish(sdk::Registry &registry);
};

void cambricon_cnnl_layer_norm_training::publish(sdk::Registry &registry) {
  registry.add_variant<LN>({id, LN::hash, supports,
      [](const Context &, const LN::Args &a, const LN::Attrs &) {
        return std::make_unique<Forward>(a);
      }, device});
#ifdef INFINIOPS_CAMBRICON_CNNL_LN_AUTO
  registry.install_selector<LN>(device,
      [](const sdk::Registry &reg, const Context &ctx, const LN::Args &a,
         const LN::Attrs &attrs, sdk::Use, std::optional<bool> capture)
          -> std::optional<sdk::Plan<LN>> {
        const auto width = a.input.size(-1);
        if (capture.value_or(false) || !a.weight || !a.bias || a.mean.numel() < 128 ||
            (width != 1024 && width != 1152) || !supports(ctx, a, attrs))
          return std::nullopt;
        return reg.prepare_fixed<LN>(ctx, a, attrs, Policy{id});
      });
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_cnnl_layer_norm_training)
