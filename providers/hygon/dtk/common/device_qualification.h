#pragma once

#include <infini/ops/runtime.h>

#include <string>

namespace infini::ops::hygon {
template <class Runtime>
Support qualify_current_device(const Context &context, const char *operation) {
  int current = -1;
  if (Runtime::GetDevice(&current) != Runtime::kSuccess || current < 0)
    return Support::No(std::string("Hygon ") + operation +
                       " could not query the current device");
  if (context.device.type() != Device::Type::kHygon ||
      context.device.index() != current)
    return Support::No(std::string("Hygon ") + operation +
                       " requires its owning device");
  return Support::Yes();
}
} // namespace infini::ops::hygon
