#include <infini/ops/contracts/cos.h>
#include <infini/ops/contracts/sin.h>

#include "../common/runtime.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>

namespace {
using namespace infini::ops;
namespace vendor = cambricon::cnnl;
constexpr auto device = Device::Type::kCambricon;

template <bool Cosine>
using Contract = std::conditional_t<Cosine, contracts::Cos, contracts::Sin>;

template <bool Cosine>
Support supports(const Context &ctx, const typename ::Contract<Cosine>::Args &args,
                 const typename ::Contract<Cosine>::Attrs &) {
  if (ctx.device.type() != device || !ctx.stream ||
      args.input.device() != ctx.device || args.out.device() != ctx.device ||
      args.input.dtype() != DataType::kFloat32 || args.out.dtype() != DataType::kFloat32 ||
      !args.input.IsContiguous() || !args.out.IsContiguous() ||
      args.input.numel() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    return Support::No("CNNL trigonometric requires contiguous FP32 tensors within int32 length and an explicit stream");
  int ordinal = -1;
  vendor::check<true>(cnrtGetDevice(&ordinal) == cnrtSuccess, "query trigonometric device");
  if (ordinal < 0 || static_cast<std::size_t>(ordinal) != ctx.device.index())
    return Support::No("CNNL trigonometric requires its owning current device");
  return Support::Yes();
}

template <bool Cosine>
class Plan final : public sdk::Implementation<::Contract<Cosine>> {
public:
  explicit Plan(const typename ::Contract<Cosine>::Args &args) {
    if (!args.input.numel()) return;
    const auto length = static_cast<std::int64_t>(args.input.numel());
    const std::int64_t stride = 1;
    // Only adopt successfully created objects. A failed vendor create call
    // does not transfer ownership of any value left in its output argument.
    cnnlHandle_t handle = nullptr;
    vendor::check<true>(cnnlCreate(&handle) == CNNL_STATUS_SUCCESS && handle,
                        "create CNNL trigonometric handle");
    handle_.reset(handle);
    cnnlTensorDescriptor_t desc = nullptr;
    vendor::check<true>(cnnlCreateTensorDescriptor(&desc) == CNNL_STATUS_SUCCESS && desc,
                        "create CNNL trigonometric descriptor");
    descriptor_.reset(desc);
    vendor::check<true>(cnnlSetTensorDescriptorEx_v2(desc, CNNL_LAYOUT_ARRAY,
                        CNNL_DTYPE_FLOAT, 1, &length, &stride) == CNNL_STATUS_SUCCESS,
                        "configure CNNL trigonometric descriptor");
  }

  bool capture_safe() const override { return false; }

  // The caller retains the plan until stream completion, as for the other
  // CNNL packages. No private allocation, synchronization or graph claim.
  void execute(const Context &ctx, const typename ::Contract<Cosine>::Args &args,
               const typename ::Contract<Cosine>::Attrs &) override {
    if (!args.input.numel()) return;
    vendor::check<true>(cnnlSetQueue(handle_.get(), static_cast<cnrtQueue_t>(ctx.stream)) ==
                           CNNL_STATUS_SUCCESS, "set CNNL trigonometric queue");
    // CNNL documents high-accuracy results for angles in [-1000, 1000].
    // Larger RoPE angles are checked separately during model qualification.
    const auto status = Cosine
        ? cnnlCos_v2(handle_.get(), CNNL_COMPUTATION_HIGH_PRECISION, descriptor_.get(),
                     args.input.data(), descriptor_.get(), const_cast<void *>(args.out.data()))
        : cnnlSin_v2(handle_.get(), CNNL_COMPUTATION_HIGH_PRECISION, descriptor_.get(),
                     args.input.data(), descriptor_.get(), const_cast<void *>(args.out.data()));
    vendor::check<true>(status == CNNL_STATUS_SUCCESS, "submit CNNL trigonometric");
  }

private:
  vendor::Handle handle_;
  vendor::Descriptor descriptor_;
};

template <bool Cosine>
void add(sdk::Registry &registry, const char *name) {
  using Op = ::Contract<Cosine>;
  const auto id = std::string(name) + ":" + Op::hash;
  registry.add<Op>({id, Op::hash, supports<Cosine>,
      [](const Context &, const typename Op::Args &args, const typename Op::Attrs &) {
        return std::make_unique<Plan<Cosine>>(args);
      }, device});
  registry.set_default<Op>(device, id);
}

struct cambricon_cnnl_trigonometric final {
  static void publish(sdk::Registry &registry);
};

void cambricon_cnnl_trigonometric::publish(sdk::Registry &registry) {
  add<false>(registry, "cambricon.cnnl.sin");
  add<true>(registry, "cambricon.cnnl.cos");
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_cnnl_trigonometric)
