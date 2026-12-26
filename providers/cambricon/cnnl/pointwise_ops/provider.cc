#include "../common/runtime.h"
#include "../common/workspace.h"
#include <infini/ops/contracts/exp.h>
#include <infini/ops/contracts/log.h>
#include <infini/ops/contracts/silu_backward.h>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
using namespace infini::ops;
namespace rt = infini::rt::runtime;
namespace vendor = cambricon::cnnl;
constexpr auto device = Device::Type::kCambricon;
template <class Op> constexpr bool silu = std::is_same_v<Op, contracts::SiluBackward>;

void check(cnnlStatus_t status, const char *what) {
  vendor::check<true>(status == CNNL_STATUS_SUCCESS, what);
}

template <class Op> const Tensor &output(const typename Op::Args &a) {
  if constexpr (silu<Op>) return a.grad_input;
  else return a.out;
}

template <class Op> Support supports(const Context &ctx, const typename Op::Args &a,
                                      const typename Op::Attrs &) {
  const auto dense = [&](const Tensor &t) { return t.device() == ctx.device && t.IsContiguous(); };
  if (!ctx.stream || ctx.device.type() != device || !dense(a.input) || !dense(output<Op>(a)) ||
      a.input.numel() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    return Support::No("CNNL requires dense tensors within INT32 length on a Cambricon queue");
  if constexpr (silu<Op>) {
    if (!dense(a.grad_output) ||
        (a.input.dtype() != DataType::kFloat32 && a.input.dtype() != DataType::kBFloat16))
      return Support::No("CNNL SiLU backward requires dense FP32 or BF16 gradients");
  } else if (a.input.dtype() != DataType::kFloat32) {
    return Support::No("CNNL Exp and Log require FP32");
  }
  int current = -1;
  vendor::check<true>(cnrtGetDevice(&current) == cnrtSuccess, "CNNL query current device");
  if (current < 0 || static_cast<std::size_t>(current) != ctx.device.index())
    return Support::No("CNNL requires its owning current device");
  return Support::Yes();
}

struct Release {
  void operator()(cnnlActivationDescriptor_t p) const noexcept {
    (void)cnnlDestroyActivationDescriptor(p);
  }
};

// This CNNL/device pair evaluates high-precision BF16 SiLU backward with
// the same rounding as FP32 promotion for every BF16 (input, gradient)
// pair. Keep the explicit casts on other runtimes and small inputs.
bool direct_silu_bf16(const Tensor &input) {
  if (input.dtype() != DataType::kBFloat16 || input.numel() < 4096) return false;
  int major = 0, minor = 0, patch = 0;
  cnnlGetLibVersion(&major, &minor, &patch);
  cnrtDeviceProp_t prop{};
  return major == 2 && minor == 2 && patch == 14 &&
         cnrtGetDeviceProperties(&prop, static_cast<int>(input.device().index())) == cnrtSuccess &&
         std::strcmp(prop.name, "MLU590-M9D") == 0;
}

template <class Op> class Plan final : public sdk::Implementation<Op> {
  vendor::Handle handle_;
  vendor::Descriptor compute_, bf16_;
  std::unique_ptr<std::remove_pointer_t<cnnlActivationDescriptor_t>, Release> activation_;
  std::size_t stride_ = 0;

 public:
  explicit Plan(const typename Op::Args &a) {
    if (!a.input.numel()) return;
    handle_ = vendor::create_handle<true>();
    const int64_t count = a.input.numel(), step = 1;
    const bool direct = silu<Op> && direct_silu_bf16(a.input);
    const auto dtype = direct ? DataType::kBFloat16 : DataType::kFloat32;
    compute_ = vendor::create_descriptor<true>(dtype, 1, &count, &step);
    // Round each FP32 temporary up to the CNNL workspace alignment.
    stride_ = (a.input.numel() * sizeof(float) + 255) & ~std::size_t(255);
    if constexpr (silu<Op>) {
      if (!direct && a.input.dtype() == DataType::kBFloat16)
        bf16_ = vendor::create_descriptor<true>(DataType::kBFloat16, 1, &count, &step);
      cnnlActivationDescriptor_t raw{};
      vendor::check<true>(cnnlCreateActivationDescriptor(&raw) == CNNL_STATUS_SUCCESS && raw,
                          "CNNL create SiLU descriptor");
      activation_.reset(raw);
      cnnlActivationMode_t mode = CNNL_ACTIVATION_SILU;
      cnnlActivationPreference_t precision = CNNL_ACTIVATION_HIGH_PRECISION;
      check(cnnlSetActivationDescAttr(raw, CNNL_ACTIVATION_MODE, &mode, sizeof(mode)), "SiLU mode");
      check(cnnlSetActivationDescAttr(raw, CNNL_ACTIVATION_PREFERENCE, &precision, sizeof(precision)),
            "SiLU precision");
    }
  }

  std::size_t workspace_size_in_bytes() const override {
    if constexpr (silu<Op>) return bf16_ ? 3 * stride_ : 0;
    return stride_; // Preserve exact aliases across rebindings.
  }

  void execute(const Context &ctx, const typename Op::Args &a, const typename Op::Attrs &) override {
    if (!a.input.numel()) return;
    auto *out = const_cast<void *>(output<Op>(a).data());
    auto handle = handle_.get();
    auto fp = compute_.get();
    check(cnnlSetQueue(handle, static_cast<cnrtQueue_t>(ctx.stream)), "CNNL queue");
    if constexpr (silu<Op>) {
      const void *x = a.input.data(), *dy = a.grad_output.data();
      void *dx = out;
      if (bf16_) {
        vendor::check_workspace(ctx, workspace_size_in_bytes(), {&a.input, &a.grad_output, &a.grad_input});
        auto *fp32_workspace = static_cast<unsigned char *>(ctx.workspace);
        check(cnnlCastDataType(handle, bf16_.get(), x, CNNL_CAST_BFLOAT16_TO_FLOAT, fp, fp32_workspace),
              "CNNL promote SiLU input");
        check(cnnlCastDataType(handle, bf16_.get(), dy, CNNL_CAST_BFLOAT16_TO_FLOAT, fp, fp32_workspace + stride_),
              "CNNL promote SiLU gradient");
        x = fp32_workspace;
        dy = fp32_workspace + stride_;
        dx = fp32_workspace + 2 * stride_;
      }
      check(cnnlActivationBackward(handle, activation_.get(), nullptr, nullptr, nullptr,
                                  fp, dy, fp, x, nullptr, fp, dx), "CNNL SiLU backward");
      if (bf16_)
        check(cnnlCastDataType(handle, fp, dx, CNNL_CAST_FLOAT_TO_BFLOAT16, bf16_.get(), out),
              "CNNL store SiLU gradient");
    } else {
      vendor::check_workspace(ctx, stride_, {&a.input, &a.out});
      void *result = a.input.data() == out ? ctx.workspace : out;
      if constexpr (std::is_same_v<Op, contracts::Exp>)
        check(cnnlExp(handle, fp, a.input.data(), fp, result), "CNNL Exp");
      else
        check(cnnlLog_v2(handle, CNNL_COMPUTATION_HIGH_PRECISION, CNNL_LOG_E, fp,
                         a.input.data(), fp, result), "CNNL Log");
      if (result != out && rt::MemcpyAsync(out, result, a.input.numel() * sizeof(float),
                                           rt::kMemcpyDeviceToDevice, static_cast<rt::Stream>(ctx.stream)) != rt::kSuccess)
        throw std::runtime_error("CNNL unary result copy failed");
    }
  }
};

template <class Op> void add(sdk::Registry &registry, const char *name) {
  const auto id = std::string("cambricon.cnnl.") + name + ":" + Op::hash;
  registry.add<Op>({id, Op::hash, supports<Op>,
      [](const Context &, const typename Op::Args &a, const typename Op::Attrs &) {
        return std::make_unique<Plan<Op>>(a);
      }, device});
  registry.set_default<Op>(device, id);
}
struct cambricon_cnnl_pointwise_ops final {
  static void publish(sdk::Registry &registry);
};

void cambricon_cnnl_pointwise_ops::publish(sdk::Registry &registry) {
  add<contracts::Exp>(registry, "exp");
  add<contracts::Log>(registry, "log");
  add<contracts::SiluBackward>(registry, "silu_backward");
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_cnnl_pointwise_ops)
