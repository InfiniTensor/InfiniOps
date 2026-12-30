#pragma once
#include "base/compact_bf16_cache.h"
#include "native/cuda/mars/runtime_.h"
namespace infini::ops {
template <>
class Operator<CompactBf16Cache, Device::Type::kMars> final
    : public CompactBf16Cache {
 public:
  using CompactBf16Cache::CompactBf16Cache;
  bool capture_safe() const override { return true; }
  void operator()(Tensor q, const int64_t mode, const Tensor k, const Tensor v,
                  const std::optional<Tensor> bias, const Tensor positions,
                  const Tensor rope, const Tensor slots, const Tensor lengths,
                  const Tensor pages, const std::optional<Tensor> offsets,
                  Tensor cache, Tensor tags, Tensor out) const override;
};
}  // namespace infini::ops
