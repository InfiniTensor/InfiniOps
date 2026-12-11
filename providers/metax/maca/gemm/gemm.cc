#include <infini/ops/contracts/gemm.h>

#include "../../../common/cuda_style/gemm/layout.h"
#include "../common/primary_handle.h"
#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Gemm;
constexpr auto device = Device::Type::kMetax;

using metax::ContextIdentity;
using metax::current_context;

struct GemmLibrary {
  using Handle = mcblasHandle_t;
  static constexpr const char *name = "GEMM";
  static constexpr auto success = MCBLAS_STATUS_SUCCESS;
  static constexpr auto create = mcblasCreate;
  static constexpr auto destroy = mcblasDestroy;
};

class GemmPlan final : public sdk::Kernel<Contract> {
public:
  GemmPlan(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs)
      : submission_(args.a, args.b, args.y, attrs.trans_a.value_or(0)),
        ordinal_(context.device.index()), owner_(current_context()) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    if (!(current_context() == owner_))
      throw std::invalid_argument("MetaX GEMM requires its preparing native context");
    const auto handle = metax::primary_handle<GemmLibrary>(ordinal_, owner_);
    submission_.bind_stream(handle, static_cast<mcStream_t>(context.stream));
    submission_.run(handle, args.a, args.b, args.y, attrs.trans_a.value_or(0),
                    attrs.trans_b.value_or(0), attrs.alpha.value_or(1.0f), 0.0f);
  }

private:
  const metax::GemmSubmission submission_;
  const int ordinal_;
  const ContextIdentity owner_;
};

Support qualify_gemm(const Context &context, const Contract::Args &args,
                     const Contract::Attrs &attrs) {
  if (attrs.full_fp32)
    return Support::No("MetaX native GEMM uses the frozen precision policy");
  int current = -1;
  if (mcGetDevice(&current) != mcSuccess ||
      current != context.device.index())
    return Support::No("MetaX GEMM requires its owning device");
  const auto native_context = current_context();
  if (!native_context.context)
    return Support::No("MetaX GEMM requires an active native context");
  if (context.stream) {
    mcCtx_t stream_context{};
    if (mcStreamGetCtx(static_cast<mcStream_t>(context.stream), &stream_context) !=
            mcSuccess ||
        stream_context != native_context.context)
      return Support::No("MetaX GEMM requires a stream in the active native context");
  }
  if (!metax::is_active_primary<GemmLibrary>(current, native_context))
    return Support::No("MetaX GEMM supports the runtime primary context");
  return cuda_style::qualify_gemm_storage(args);
}

void register_gemm(sdk::Registry &registry) {
  const auto id = std::string("pilot.metax.gemm.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash, qualify_gemm,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<GemmPlan>(context, args, attrs);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(metax_maca_gemm, register_gemm)
