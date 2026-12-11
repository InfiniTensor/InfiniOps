#pragma once

#include <infini/ops/experimental/tuning_artifact.h>

#include <cstring>
#include <limits>

namespace infini::ops::experimental::tuning::key_detail {

class Encoder {
public:
  Encoder(std::string_view contract_hash, Device device) : bytes_("IOK1") {
    bytes_.append(contract_hash);
    append(device);
  }
  std::string finish() && { return std::move(bytes_); }

  void append(bool value) { artifact_detail::append_integer(bytes_, value, 1); }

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
