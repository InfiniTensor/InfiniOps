#pragma once

#include "torch/metax/c10.h"

namespace infini::ops::compat {

inline Support alternate_aten_context(const Context &context) {
  if (context.device.type() == Device::Type::kCpu &&
      (context.device.index() != 0 || context.stream))
    return Support::No("ATen CPU execution requires device zero and a null stream");
  return Support::Yes();
}

template <Device::Type DeviceType, class Run>
void run_aten_alternate_on_stream(void *stream, int index, const Run &run) {
  if constexpr (DeviceType == Device::Type::kMetax) {
    const typename C10<DeviceType>::StreamGuard guard{
        C10<DeviceType>::GetStreamFromExternal(stream, index)};
    run();
  } else {
    run();
  }
}
} // namespace infini::ops::compat
