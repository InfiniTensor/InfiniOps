#include <infini/ops/contracts/argmax.h>
#include "row_reduction.h"
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>
#include <common/maca_fp16.h>
#include <common/maca_bfloat16.h>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace {
using namespace infini::ops;
using Contract = contracts::Argmax;
constexpr auto device = Device::Type::kMetax;

Support supported(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
  const bool vector = args.input.ndim() == 1 && !attrs.dim && args.out.ndim() == 0;
  const bool matrix = args.input.ndim() == 2 && attrs.dim &&
                      (*attrs.dim == 1 || *attrs.dim == -1) && args.out.ndim() == 1 &&
                      args.out.size(0) == args.input.size(0);
  if ((!vector && !matrix) || !args.input.IsContiguous() || !args.out.IsContiguous() ||
      args.out.dtype() != DataType::kInt64 || attrs.keepdim || !args.input.size(-1) ||
      (args.input.dtype() != DataType::kFloat32 && args.input.dtype() != DataType::kFloat16 &&
       args.input.dtype() != DataType::kBFloat16) ||
      args.input.size(0) > std::numeric_limits<int>::max() ||
      args.input.size(-1) > std::numeric_limits<int>::max())
    return Support::No("MetaX Argmax supports contiguous floating vectors or row-wise matrices");
  int ordinal = -1;
  mcCtx_t active{};
  if (mcGetDevice(&ordinal) != mcSuccess || ordinal != context.device.index() ||
      mcCtxGetCurrent(&active) != mcSuccess || !active)
    return Support::No("MetaX Argmax requires active tensor device and context");
  if (context.stream) {
    mcCtx_t owner{};
    if (mcStreamGetCtx(static_cast<mcStream_t>(context.stream), &owner) != mcSuccess || owner != active)
      return Support::No("MetaX Argmax requires stream in the active context");
  }
  return Support::Yes();
}

class ArgmaxPlan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &) override {
    const auto rows = args.input.ndim() == 1 ? 1 : args.input.size(0);
    const auto width = args.input.size(-1);
    if (!rows) return;
    auto stream = static_cast<mcStream_t>(context.stream);
    auto out = static_cast<int64_t *>(const_cast<void *>(args.out.data()));
    unsigned blocks = static_cast<unsigned>(rows < 65535 ? rows : 65535);
    if (args.input.dtype() == DataType::kFloat32)
      argmax_kernel<<<blocks, 256, 0, stream>>>(static_cast<const float *>(args.input.data()), out, rows, width);
    else if (args.input.dtype() == DataType::kFloat16)
      argmax_kernel<<<blocks, 256, 0, stream>>>(static_cast<const __half *>(args.input.data()), out, rows, width);
    else
      argmax_kernel<<<blocks, 256, 0, stream>>>(static_cast<const __maca_bfloat16 *>(args.input.data()), out, rows, width);
    auto status = mcPeekAtLastError();
    if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status));
  }
};

struct metax_maca_argmax final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_argmax::publish(sdk::Registry &registry) {
  const auto id = std::string("metax.maca.argmax:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supported,
    [](const Context &, const Contract::Args &, const Contract::Attrs &) { return std::make_unique<ArgmaxPlan>(); }, device});
  registry.set_default<Contract>(device, id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_argmax)
