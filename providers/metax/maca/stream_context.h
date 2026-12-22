#pragma once

#include <infini/ops/provider_sdk.h>
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>

namespace infini::ops::metax {
inline bool owns_stream(const Context &context) {
  if (context.device.type() != Device::Type::kMetax || !context.stream)
    return false;
  int ordinal = -1;
  if (mcGetDevice(&ordinal) != mcSuccess || ordinal < 0 ||
      static_cast<std::size_t>(ordinal) != context.device.index())
    return false;
  mcCtx_t current{}, owner{};
  return mcCtxGetCurrent(&current) == mcSuccess && current &&
         mcStreamGetCtx(static_cast<mcStream_t>(context.stream), &owner) == mcSuccess &&
         owner == current;
}
} // namespace infini::ops::metax
