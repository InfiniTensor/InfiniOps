#pragma once

#include <infini/ops/provider_sdk.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>

namespace infini::ops::compat {

// Owning metadata only: no data pointer, borrowed range, or TensorView state.
// Keep shape and stride cardinalities independent, including invalid metadata;
// validation and its exception order belong to the caller's existing protocol.
class OwnedTensorMetadata {
public:
  static constexpr std::size_t inline_capacity = 8;

  explicit OwnedTensorMetadata(const Tensor &value)
      : shape_size_(value.shape().size()),
        strides_size_(value.strides().size()), dtype_(value.dtype()),
        device_(value.device()) {
    initialize(value.shape().data(), value.strides().data());
  }

  OwnedTensorMetadata(const OwnedTensorMetadata &other)
      : shape_size_(other.shape_size_), strides_size_(other.strides_size_),
        dtype_(other.dtype_), device_(other.device_) {
    initialize(other.shape_data(), other.strides_data());
  }

  OwnedTensorMetadata(OwnedTensorMetadata &&other) noexcept
      : shape_size_(other.shape_size_), strides_size_(other.strides_size_),
        dtype_(other.dtype_), device_(other.device_) {
    move_storage(other);
  }

  OwnedTensorMetadata &operator=(const OwnedTensorMetadata &other) {
    if (this != &other) {
      // Allocate and copy before replacing any destination state.
      OwnedTensorMetadata replacement(other);
      *this = std::move(replacement);
    }
    return *this;
  }

  OwnedTensorMetadata &operator=(OwnedTensorMetadata &&other) noexcept {
    if (this != &other) {
      release_storage();
      shape_size_ = other.shape_size_;
      strides_size_ = other.strides_size_;
      dtype_ = other.dtype_;
      device_ = other.device_;
      move_storage(other);
    }
    return *this;
  }

  ~OwnedTensorMetadata() { release_storage(); }

  // Debug/inspection helper only. The returned Tensor owns its metadata and
  // always has null data; it never exposes the snapshot's internal storage.
  Tensor view() const {
    return Tensor(nullptr, Tensor::ShapeView(shape_data(), shape_size_), dtype_,
                  device_, Tensor::StridesView(strides_data(), strides_size_));
  }

  bool matches(const Tensor &value) const {
    const auto shape = value.shape();
    const auto strides = value.strides();
    return value.dtype() == dtype_ && value.device() == device_ &&
           shape.size() == shape_size_ && strides.size() == strides_size_ &&
           equal(shape_data(), shape.data(), shape_size_) &&
           equal(strides_data(), strides.data(), strides_size_);
  }

  bool operator==(const OwnedTensorMetadata &other) const {
    return dtype_ == other.dtype_ && device_ == other.device_ &&
           shape_size_ == other.shape_size_ &&
           strides_size_ == other.strides_size_ &&
           equal(shape_data(), other.shape_data(), shape_size_) &&
           equal(strides_data(), other.strides_data(), strides_size_);
  }

  std::size_t cache_hash() const {
    auto seed = shape_size_;
    const auto *shape = shape_data();
    for (std::size_t i = 0; i < shape_size_; ++i)
      sdk::cache_hash_combine(seed, std::hash<Tensor::Size>{}(shape[i]));
    auto stride_hash = strides_size_;
    const auto *strides = strides_data();
    for (std::size_t i = 0; i < strides_size_; ++i)
      sdk::cache_hash_combine(stride_hash,
                              std::hash<Tensor::Stride>{}(strides[i]));
    sdk::cache_hash_combine(seed, stride_hash);
    sdk::cache_hash_combine(seed, static_cast<std::size_t>(dtype_));
    sdk::cache_hash_combine(seed, static_cast<std::size_t>(device_.type()));
    sdk::cache_hash_combine(seed, static_cast<std::size_t>(device_.index()));
    return seed;
  }

private:
  using Size = Tensor::Size;
  using Stride = Tensor::Stride;
  static_assert(std::is_trivially_copyable_v<Size> &&
                std::is_trivially_copyable_v<Stride>);
  static_assert(alignof(Size) <= alignof(std::max_align_t) &&
                alignof(Stride) <= alignof(std::max_align_t));
  static_assert(std::is_nothrow_copy_assignable_v<Device>);

  struct InlineStorage {
    Size shape[inline_capacity];
    Stride strides[inline_capacity];
    // Tail elements are intentionally uninitialized and never copied or read.
    InlineStorage() noexcept {}
  };
  struct HeapStorage {
    void *allocation;
    Size *shape;
    Stride *strides;
  };
  union Storage {
    InlineStorage local;
    HeapStorage heap;
    Storage() noexcept : local() {}
    ~Storage() {}
  } storage_;

  bool is_inline() const noexcept {
    return shape_size_ <= inline_capacity && strides_size_ <= inline_capacity;
  }

  const Size *shape_data() const noexcept {
    return is_inline() ? storage_.local.shape : storage_.heap.shape;
  }
  const Stride *strides_data() const noexcept {
    return is_inline() ? storage_.local.strides : storage_.heap.strides;
  }

  template <class T>
  static bool equal(const T *left, const T *right, std::size_t size) {
    return size == 0 || std::equal(left, left + size, right);
  }
  template <class T>
  static void copy(T *to, const T *from, std::size_t size) noexcept {
    if (size)
      std::memcpy(to, from, size * sizeof(T));
  }

  static std::size_t checked_bytes(std::size_t count, std::size_t size) {
    if (count > std::numeric_limits<std::size_t>::max() / size)
      throw std::length_error("owned tensor metadata exceeds address space");
    return count * size;
  }
  static std::size_t checked_add(std::size_t left, std::size_t right) {
    if (left > std::numeric_limits<std::size_t>::max() - right)
      throw std::length_error("owned tensor metadata exceeds address space");
    return left + right;
  }

  void initialize(const Size *shape, const Stride *strides) {
    if (is_inline()) {
      copy(storage_.local.shape, shape, shape_size_);
      copy(storage_.local.strides, strides, strides_size_);
      return;
    }
    const auto shape_bytes = checked_bytes(shape_size_, sizeof(Size));
    const auto stride_bytes = checked_bytes(strides_size_, sizeof(Stride));
    const auto stride_offset =
        checked_add(shape_bytes, alignof(Stride) - 1) & ~(alignof(Stride) - 1);
    const auto bytes = checked_add(stride_offset, stride_bytes);
    struct Deleter {
      void operator()(void *pointer) const noexcept {
        ::operator delete(pointer);
      }
    };
    std::unique_ptr<void, Deleter> allocation(::operator new(bytes));
    auto *shape_storage = static_cast<Size *>(allocation.get());
    auto *stride_storage = reinterpret_cast<Stride *>(
        static_cast<unsigned char *>(allocation.get()) + stride_offset);
    if (shape_size_)
      shape_storage =
          ::new (static_cast<void *>(shape_storage)) Size[shape_size_];
    if (strides_size_)
      stride_storage =
          ::new (static_cast<void *>(stride_storage)) Stride[strides_size_];
    copy(shape_storage, shape, shape_size_);
    copy(stride_storage, strides, strides_size_);
    storage_.local.~InlineStorage();
    ::new (static_cast<void *>(&storage_.heap))
        HeapStorage{allocation.release(), shape_storage, stride_storage};
  }

  void move_storage(OwnedTensorMetadata &other) noexcept {
    if (is_inline()) {
      copy(storage_.local.shape, other.storage_.local.shape, shape_size_);
      copy(storage_.local.strides, other.storage_.local.strides, strides_size_);
    } else {
      storage_.local.~InlineStorage();
      ::new (static_cast<void *>(&storage_.heap))
          HeapStorage{other.storage_.heap};
      other.storage_.heap.~HeapStorage();
      ::new (static_cast<void *>(&other.storage_.local)) InlineStorage;
    }
    other.shape_size_ = 0;
    other.strides_size_ = 0;
  }

  void release_storage() noexcept {
    if (!is_inline()) {
      ::operator delete(storage_.heap.allocation);
      storage_.heap.~HeapStorage();
      ::new (static_cast<void *>(&storage_.local)) InlineStorage;
    }
  }

  std::size_t shape_size_;
  std::size_t strides_size_;
  DataType dtype_;
  Device device_;
};

} // namespace infini::ops::compat
