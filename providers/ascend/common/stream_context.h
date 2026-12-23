#pragma once
#include <infini/ops/runtime.h>
#include <acl/acl.h>
#include <cstring>
#include <stdexcept>

namespace infini::ops::ascend {
// Accept streams supplied by the runtime. Recheck the active context and
// stream handle before plan reuse. Qualified SDKs also supply a stream ID
// query to detect recycled handles. Older SDKs require stable stream lifetimes.
template <auto GetStreamId>
struct StreamBinding {
  aclrtContext owner = nullptr;
  aclrtStream stream = nullptr;
  int32_t stream_id = -1;

  static StreamBinding current(const Context &context) {
    StreamBinding b;
    int32_t device_id = -1;
    b.stream = static_cast<aclrtStream>(context.stream);
    if (context.device.type() != Device::Type::kAscend || !b.stream || aclrtGetCurrentContext(&b.owner) != ACL_SUCCESS || !b.owner ||
        aclrtGetDevice(&device_id) != ACL_SUCCESS || device_id < 0 ||
        static_cast<std::size_t>(device_id) != context.device.index())
      return {};
    if constexpr (GetStreamId != nullptr) {
      if (GetStreamId(b.stream, &b.stream_id) != ACL_SUCCESS || b.stream_id < 0)
        return {};
    }
    const char *soc = aclrtGetSocName();
    return soc && std::strcmp(soc, "Ascend910B2C") == 0 ? b : StreamBinding{};
  }

  static StreamBinding require(const Context &context) {
    const auto binding = current(context);
    if (!binding.owner)
      throw std::invalid_argument("Ascend requires an active 910B2C context and valid stream");
    return binding;
  }

  void validate(const Context &context) const {
    const auto active = current(context);
    if (!owner || active.owner != owner || active.stream != stream || active.stream_id != stream_id)
      throw std::invalid_argument("Ascend plan requires its original context and stream");
  }
};
} // namespace infini::ops::ascend
