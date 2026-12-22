#pragma once
#include <infini/ops/contracts/gemm.h>
#include <string_view>

namespace infini::ops::sdk {
inline Policy graph_record_policy(Device::Type device, std::string_view key) {
  if (device == Device::Type::kHygon && key == contracts::Gemm::key)
    return {std::string("hygon.dtk.gemm.record:") + contracts::Gemm::hash};
  return {};
}
} // namespace infini::ops::sdk
