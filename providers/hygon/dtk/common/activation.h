#pragma once

#include <infini/ops/provider_sdk.h>

#include "device_qualification.h"

#include <cstdint>
#include <limits>

namespace infini::ops::hygon {
template <class Backend>
Support qualify_activation(const Context &context, Tensor::Size elements) {
  constexpr auto limit = std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
  if (elements > limit)
    return Support::No("Hygon activation exceeds the kernel index range");
  return qualify_current_device<Backend>(context, "activation");
}

template <class Contract, class Backend, class Prepare>
void add_activation(sdk::Registry &registry, const char *physical_id, Prepare prepare) {
  const auto id = std::string(physical_id) + ":" + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const typename Contract::Args &args,
         const typename Contract::Attrs &) {
        return qualify_activation<Backend>(context, args.out.numel());
      },
      [prepare](const Context &, const typename Contract::Args &args,
         const typename Contract::Attrs &) { return prepare(args); },
      Backend::kDeviceType});
  registry.set_default<Contract>(Backend::kDeviceType, id);
}
} // namespace infini::ops::hygon
