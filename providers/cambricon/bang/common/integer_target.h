#pragma once

#include <infini/ops/runtime.h>
#include <cnrt.h>
#include <cstring>

namespace infini::ops::cambricon::integer {
inline bool current_queue_device(const Context &ctx) {
  int ordinal = -1;
  return ctx.device.type() == Device::Type::kCambricon && ctx.stream &&
         cnrtGetDevice(&ordinal) == cnrtSuccess && ordinal >= 0 &&
         static_cast<std::size_t>(ordinal) == ctx.device.index();
}

inline bool qualified_chip(const Context &ctx) {
  cnrtDeviceProp_t prop{};
  return cnrtGetDeviceProperties(&prop, static_cast<int>(ctx.device.index())) == cnrtSuccess &&
         std::strcmp(prop.name, "MLU590-M9D") == 0;
}
} // namespace infini::ops::cambricon::integer
