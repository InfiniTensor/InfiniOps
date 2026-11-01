#pragma once

#include <infini/ops/compat/generated.h>

#include <string_view>
#include <type_traits>

namespace infini::ops::lm_add {
// Private execution argument, never a public Tensor ABI or prepared member.
// Constructors keep the original owning RT TensorView signature. OpenMP joins
// before run returns; CUDA receives data/device-metadata pointers, never this
// host proxy. The exact pinned bodies are checked by prepare_native_add.py.
class INFINIOPS_INTERNAL BorrowedTensor {
public:
  explicit BorrowedTensor(const Tensor &value) noexcept : value_(&value) {}
  BorrowedTensor(Tensor &&) = delete;
  BorrowedTensor(const Tensor &&) = delete;
  void *data() { return const_cast<void *>(value_->data()); }
  const void *data() const { return value_->data(); }
  auto shape() const { return value_->shape(); }
  auto strides() const { return value_->strides(); }
  const auto &dtype() const { return value_->dtype(); }
  const auto &device() const { return value_->device(); }
  auto ndim() const { return value_->ndim(); }
  auto size(Tensor::Index index) const { return value_->size(index); }
  auto stride(Tensor::Index index) const { return value_->stride(index); }
  auto numel() const { return value_->numel(); }

private:
  const Tensor *value_;
};
static_assert(std::is_trivially_copyable_v<BorrowedTensor>);
static_assert(sizeof(BorrowedTensor) == sizeof(const Tensor *));
static_assert(!std::is_constructible_v<BorrowedTensor, Tensor &&>);
static_assert(!std::is_constructible_v<BorrowedTensor, const Tensor &&>);
static_assert(std::is_same_v<compat::AddOverload0::Values,
                             std::tuple<Tensor, Tensor, double, Tensor>>);
static_assert(
    std::string_view(compat::AddOverload0::hash) ==
    "9f832035dced3f7c43c8b0ea76baec3e39c1a337a3364d39444eeb18931b37bf");
} // namespace infini::ops::lm_add
