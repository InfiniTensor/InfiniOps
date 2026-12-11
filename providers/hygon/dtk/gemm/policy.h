#pragma once

#include "../../../common/cuda_style/gemm/layout.h"
#include "handle_policy.h"

namespace infini::ops::hygon {
inline Support qualify_gemm(const Context &context,
                            const contracts::Gemm::Args &args, int current) {
  if (context.device.type() != Device::Type::kHygon || current < 0 ||
      current != context.device.index())
    return Support::No("Hygon GEMM requires its owning device");
  return cuda_style::qualify_gemm_storage(args);
}

} // namespace infini::ops::hygon
