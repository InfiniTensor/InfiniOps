#pragma once

#include <infini/ops/experimental/tuning_artifact.h>

#include <cstring>
#include <limits>

namespace infini::ops::experimental::tuning::key_detail {

// Generated specializations enumerate bindings in contract order. Metadata
// already identifies optional presence, list boundaries, dtype and layout.
template <class Contract> struct AliasKey;

class Aliases {
  struct Range {
    Device device;
    std::uintptr_t begin, end;
  };
  std::array<Range, 8> local_;
  std::vector<Range> overflow_;
  std::size_t count_ = 0;
  std::string bytes_;

public:
  bool add(const std::optional<Tensor> &value) { return !value || add(*value); }
  bool add(const std::vector<Tensor> &values) {
    for (const auto &value : values)
      if (!add(value)) return false;
    return true;
  }
  bool add(const Tensor &value) {
    if (!::infini::ops::detail::has_matching_strides(value)) return false;
    for (auto extent : value.shape())
      if (!extent) return true;
    // A nonempty descriptor with no storage cannot establish disjointness.
    const auto begin = reinterpret_cast<std::uintptr_t>(value.data());
    const auto width = value.element_size();
    if (!begin || !width) return false;
    const auto available = (std::numeric_limits<std::uintptr_t>::max() - begin) / width;
    if (!available) return false;
    std::uintptr_t span = 1;
    for (std::size_t axis = 0; axis < value.ndim(); ++axis) {
      const auto stride = value.stride(axis);
      if (stride < 0 || (stride && value.size(axis) - 1 > (available - span) / stride))
        return false;
      span += (value.size(axis) - 1) * stride;
    }
    // Bound list work by IOT1's record limit (each tensor costs >=40 bytes).
    if (count_ >= 16384 / 40) return false;
    const auto end = begin + span * width;
    for (std::size_t i = 0; i < count_; ++i) {
      const auto &prior = i < local_.size() ? local_[i] : overflow_[i - local_.size()];
      if (prior.device != value.device() || prior.end <= begin || end <= prior.begin)
        continue;
      // Even overlapping strided envelopes with holes are safe to distinguish.
      // Record directed byte displacement, never an absolute address.
      if (bytes_.empty()) bytes_ = "AL1";
      artifact_detail::append_integer(bytes_, i, 2);
      artifact_detail::append_integer(bytes_, count_, 2);
      artifact_detail::append_integer(bytes_, begin < prior.begin, 1);
      artifact_detail::append_integer(bytes_, begin < prior.begin ? prior.begin - begin
                                                                 : begin - prior.begin, 8);
      if (bytes_.size() > 16384) return false;
    }
    const Range range{value.device(), begin, end};
    if (count_ < local_.size()) local_[count_] = range;
    else overflow_.push_back(range);
    ++count_;
    return true;
  }
  std::string finish() && { return std::move(bytes_); }
};

class Encoder {
public:
  Encoder(std::string_view contract_hash, Device device) : bytes_("IOK1") {
    bytes_.append(contract_hash);
    append(device);
  }
  std::string finish() && { return std::move(bytes_); }

  void append(bool value) { artifact_detail::append_integer(bytes_, value, 1); }

  void append(const std::string &value) {
    artifact_detail::append_integer(bytes_, value.size(), 8);
    bytes_.append(value);
  }

  template <class T, std::enable_if_t<std::is_integral_v<T>, int> = 0>
  void append(T value) {
    static_assert(sizeof(T) <= 8);
    artifact_detail::append_integer(bytes_, static_cast<std::uint64_t>(value), 8);
  }

  template <class T, std::enable_if_t<std::is_floating_point_v<T>, int> = 0>
  void append(const T &value) {
    const auto bits = floating_bits(value);
    using UInt = decltype(floating_bits(value));
    constexpr auto fraction = (UInt(1) << (std::numeric_limits<T>::digits - 1)) - 1;
    constexpr auto magnitude = std::numeric_limits<UInt>::max() >> 1;
    constexpr auto exponent = magnitude ^ fraction;
    if ((bits & magnitude) > exponent)
      throw std::invalid_argument("NaN tuning key attribute");
    artifact_detail::append_integer(bytes_, (bits & magnitude) == 0 ? 0 : bits,
                                   sizeof(bits));
  }

  template <class T> void representation(const T &value) {
    const auto bits = floating_bits(value);
    artifact_detail::append_integer(bytes_, bits, sizeof(bits));
  }

  void append(Device value) {
    append(static_cast<std::underlying_type_t<Device::Type>>(value.type()));
    append(value.index());
  }

  void append(const TensorMetadata &value) {
    append(value.device);
    append(static_cast<std::underlying_type_t<DataType>>(value.dtype));
    append(value.shape);
    append(value.strides);
  }

  template <class T> void append(const std::optional<T> &value) {
    append(value.has_value());
    if (value)
      append(*value);
  }

  template <class T> void append(const std::vector<T> &value) {
    append(value.size());
    for (const auto &element : value)
      append(element);
  }

private:
  template <class T> static auto floating_bits(const T &value) {
    static_assert(std::numeric_limits<T>::is_iec559 &&
                  (sizeof(T) == 4 || sizeof(T) == 8));
    std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t> bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
  }

  std::string bytes_;
};

} // namespace infini::ops::experimental::tuning::key_detail
