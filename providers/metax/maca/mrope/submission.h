#pragma once

#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>

#include <infini/ops/contracts/mrope.h>

#include <limits>
#include <stdexcept>

namespace infini::ops::metax::mrope {
using Contract = contracts::Mrope;
inline constexpr auto device = Device::Type::kMetax;
inline constexpr char provider_family[] = "pilot.metax.mrope.0";

inline Support supported_layout(const Contract::Args &args) {
  if (args.q.size(0) > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    return Support::No("MRoPE token count exceeds the MACA grid limit");
  for (const auto *tensor : {&args.q, &args.k, &args.qo, &args.ko})
    if (tensor->stride(1) != 1)
      return Support::No("MRoPE requires contiguous head coordinates");
  for (const auto *table : {&args.cos, &args.sin})
    if (table->stride(1) != 1)
      return Support::No("MRoPE requires contiguous angle columns");
  return Support::Yes();
}

inline Support owning_context(const Context &context, mcCtx_t &current) {
  int ordinal = -1;
  if (mcGetDevice(&ordinal) != mcSuccess || ordinal != context.device.index() ||
      mcCtxGetCurrent(&current) != mcSuccess || !current)
    return Support::No("MRoPE requires its active MACA device context");
  if (context.stream) {
    mcCtx_t stream_owner{};
    if (mcStreamGetCtx(static_cast<mcStream_t>(context.stream), &stream_owner) != mcSuccess ||
        stream_owner != current)
      return Support::No("MRoPE requires a stream owned by its active MACA context");
  }
  return Support::Yes();
}

INFINIOPS_INTERNAL void submit(const Context &context, const Contract::Args &args,
                               const Contract::Attrs &attrs);
} // namespace infini::ops::metax::mrope
