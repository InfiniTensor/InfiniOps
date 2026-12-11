#pragma once

#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>

#include <infini/ops/provider_sdk.h>

namespace infini::ops::metax_state {

inline Support qualify_context(const Context &context) {
  int ordinal = -1;
  mcCtx_t active{};
  if (mcGetDevice(&ordinal) != mcSuccess || ordinal != context.device.index() ||
      mcCtxGetCurrent(&active) != mcSuccess || !active)
    return Support::No("MetaX state provider requires the current device context");
  if (context.stream) {
    mcCtx_t owner{};
    if (mcStreamGetCtx(static_cast<mcStream_t>(context.stream), &owner) != mcSuccess || owner != active)
      return Support::No("MetaX state provider requires a stream in the current context");
  }
  return Support::Yes();
}

} // namespace infini::ops::metax_state
