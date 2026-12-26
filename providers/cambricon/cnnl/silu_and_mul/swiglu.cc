#include "../common/runtime.h"
#include <cnnl_extra.h>
#include <infini/ops/contracts/silu_and_mul.h>

#include <limits>
#include <string>

namespace {
using namespace infini::ops;
namespace lib = infini::ops::cambricon::cnnl;
using Op = contracts::SiluAndMul;
constexpr auto device = Device::Type::kCambricon;

void check(cnnlStatus_t status, const char *op) {
  if (status != CNNL_STATUS_SUCCESS)
    throw std::runtime_error(std::string(op) + ": " + cnnlGetErrorString(status));
}

bool qualified_runtime() {
  int major, minor, patch;
  cnnlGetLibVersion(&major, &minor, &patch);
  if (major != 2 || minor != 2 || patch != 14)
    return false;
  cnnlExtraGetLibVersion(&major, &minor, &patch);
  return major == 2 && minor == 4 && patch == 0;
}

Support supports(const Context &ctx, const Op::Args &a, const Op::Attrs &) {
  // The contract validates shapes, address spans and disjointness on every binding.
  int ordinal = -1;
  if (ctx.device.type() != device || !ctx.stream ||
      cnrtGetDevice(&ordinal) != cnrtSuccess || ordinal < 0 ||
      static_cast<std::size_t>(ordinal) != ctx.device.index())
    return Support::No("CNNL SwiGLU requires a queue on the current MLU");
  if (!qualified_runtime())
    return Support::No("CNNL SwiGLU requires CNNL 2.2.14 and CNNL-Extra 2.4.0");
  const auto type = a.out.dtype();
  if (type != DataType::kBFloat16 && type != DataType::kFloat16 &&
      type != DataType::kFloat32)
    return Support::No("CNNL SwiGLU requires BF16, FP16 or FP32");
  if (!a.input.IsContiguous() || !a.out.IsContiguous() ||
      a.input.numel() > std::numeric_limits<int>::max())
    return Support::No("CNNL SwiGLU requires dense packed input and output within INT_MAX");
  return Support::Yes();
}

class Packed final : public sdk::Implementation<Op> {
  lib::Handle handle_;
  lib::Descriptor input_, output_;
  std::unique_ptr<std::remove_pointer_t<cnnlActivationDescriptor_t>,
                  decltype(&cnnlDestroyActivationDescriptor)>
      activation_{nullptr, cnnlDestroyActivationDescriptor};
  std::unique_ptr<std::remove_pointer_t<cnnlBiasActivationGluDescriptor_t>,
                  decltype(&cnnlDestroyBiasActivationGluDescriptor)>
      glu_{nullptr, cnnlDestroyBiasActivationGluDescriptor};

public:
  explicit Packed(const Args &a) {
    if (!a.out.numel())
      return;
    handle_ = lib::create_handle<true>();
    // Dense leading dimensions are one row index. Keep each gate/value pair
    // of half-rows together, including the single-row rank-one case.
    const std::int64_t width = a.out.size(-1);
    const std::int64_t rows = a.out.numel() / width;
    const auto dense = [&](std::int64_t cols) {
      const std::int64_t shape[] = {rows, cols}, strides[] = {cols, 1};
      return lib::create_descriptor<true>(a.out.dtype(), 2, shape, strides);
    };
    input_ = dense(2 * width);
    output_ = dense(width);

    cnnlActivationDescriptor_t act = nullptr;
    check(cnnlCreateActivationDescriptor(&act), "cnnlCreateActivationDescriptor");
    activation_.reset(act);
    auto mode = CNNL_ACTIVATION_SILU;
    auto precision = CNNL_ACTIVATION_HIGH_PRECISION;
    bool efficient = false;
    check(cnnlSetActivationDescAttr(act, CNNL_ACTIVATION_MODE, &mode, sizeof(mode)),
          "SiLU mode");
    check(cnnlSetActivationDescAttr(act, CNNL_ACTIVATION_PREFERENCE, &precision,
                                    sizeof(precision)), "SiLU precision");
    check(cnnlSetActivationDescAttr(act, CNNL_ACTIVATION_EFFICIENT, &efficient,
                                    sizeof(efficient)), "SiLU efficient");
    cnnlBiasActivationGluDescriptor_t glu = nullptr;
    check(cnnlCreateBiasActivationGluDescriptor(&glu), "cnnlCreateBiasActivationGluDescriptor");
    glu_.reset(glu);
    check(cnnlSetBiasActivationGluDescriptor(glu, act, CNNL_BIAS_ACTIVATION_GLU_ALGO_V2),
          "gate-first SwiGLU");
  }

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!a.out.numel())
      return;
    check(cnnlSetQueue(handle_.get(), static_cast<cnrtQueue_t>(ctx.stream)), "cnnlSetQueue");
    check(cnnlBiasActivationGluForward_v2(handle_.get(), glu_.get(), input_.get(),
                                         a.input.data(), nullptr, nullptr, output_.get(),
                                         const_cast<void *>(a.out.data())),
          "cnnlBiasActivationGluForward_v2");
  }
};

struct CambriconCnnlPackedSilu {
  static void publish(sdk::Registry &registry);
};

void CambriconCnnlPackedSilu::publish(sdk::Registry &registry) {
  // Leave any product default in place. A standalone Registry can infer
  // this implementation when it is the only provider on Cambricon.
  registry.add<Op>({"cambricon.cnnl.silu_and_mul", Op::hash, supports,
                    [](const Context &, const Op::Args &a, const Op::Attrs &) {
                      return std::make_unique<Packed>(a);
                    }, device});
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, CambriconCnnlPackedSilu)
