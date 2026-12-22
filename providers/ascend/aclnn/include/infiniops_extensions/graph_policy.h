#pragma once
#include <infini/ops/provider_sdk.h>
#include <string_view>
#if __has_include(<infiniops_extensions/embedding_record.h>)
#include <infiniops_extensions/embedding_record.h>
#endif
#if __has_include(<infiniops_extensions/fused_record.h>)
#include <infiniops_extensions/fused_record.h>
#endif

namespace infini::ops::sdk {
// Only the product that registers the recording provider installs this
// policy. The ordinary default remains independent of allocation callbacks.
inline Policy graph_record_policy(Device::Type device, std::string_view key) {
#if __has_include(<infiniops_extensions/embedding_record.h>)
  if (device == Device::Type::kAscend && key == contracts::Embedding::key)
    return embedding_record_policy();
#endif
#if __has_include(<infiniops_extensions/fused_record.h>)
  if (device == Device::Type::kAscend && key == contracts::FusedAddRmsNorm::key)
    return fused_residual_record_policy();
#endif
  return {};
}
} // namespace infini::ops::sdk
