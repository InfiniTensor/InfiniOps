#pragma once

#include <common/maca_bfloat16.h>
#include <common/maca_fp16.h>
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>
#include <infini/ops/provider_sdk.h>
#include <stdexcept>

namespace infini::ops::metax_training {
struct Backend {
  using BFloat16 = __maca_bfloat16;
  using Stream = mcStream_t;
  static constexpr auto device = Device::Type::kMetax;
  static bool current(const Context &ctx) {
    if (ctx.stream) {
      mcCtx_t active{}, owner{};
      if (mcCtxGetCurrent(&active) != mcSuccess || !active ||
          mcStreamGetCtx(static_cast<Stream>(ctx.stream), &owner) != mcSuccess || owner != active)
        return false;
    }
    int index = -1;
    return mcGetDevice(&index) == mcSuccess && index == ctx.device.index();
  }
  static void check_launch() {
    const auto status = mcPeekAtLastError();
    if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status));
  }
};
} // namespace infini::ops::metax_training
