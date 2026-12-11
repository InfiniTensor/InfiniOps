#pragma once

#include <infini/ops/compat/generated.h>

#include <string_view>
#include <type_traits>

namespace infini::ops::lm_rms {
// Private execution argument, never a public Tensor ABI or prepared member.
// Preparation owns all nine original metadata fields; the optional private
// preparation base accepts const references only during construction. CPU
// Compute finishes before run returns; CUDA receives data/device-metadata
// pointers, never this host proxy. The exact pinned bodies are checked by
// prepare_native_rms.py.
class INFINIOPS_INTERNAL BorrowedTensor {
public:
  explicit BorrowedTensor(const Tensor &value) noexcept : value_(&value) {}
  BorrowedTensor(Tensor &&) = delete;
  BorrowedTensor(const Tensor &&) = delete;
  void *data() { return const_cast<void *>(value_->data()); }
  const void *data() const { return value_->data(); }
  const auto &dtype() const { return value_->dtype(); }
  auto numel() const { return value_->numel(); }

private:
  const Tensor *value_;
};
static_assert(std::is_trivially_copyable_v<BorrowedTensor>);
static_assert(sizeof(BorrowedTensor) == sizeof(const Tensor *));
static_assert(!std::is_constructible_v<BorrowedTensor, Tensor &&>);
static_assert(!std::is_constructible_v<BorrowedTensor, const Tensor &&>);
static_assert(std::is_same_v<compat::RmsNormOverload0::Values,
                             std::tuple<Tensor, Tensor, float, Tensor>>);
static_assert(
    std::string_view(compat::RmsNormOverload0::hash) ==
    "514d0712d8a0ba3e38eb11e2e80d8046f715616b7e0fee0bdd0a3897945d5c36");
static_assert(std::is_same_v<compat::RmsNormOverload1::Values,
                             std::tuple<Tensor, Tensor, Tensor>>);
static_assert(
    std::string_view(compat::RmsNormOverload1::hash) ==
    "450478145c9c0e907f5e257ce04767318e8e92786865ba30c36d1b72c5021f2d");
} // namespace infini::ops::lm_rms
