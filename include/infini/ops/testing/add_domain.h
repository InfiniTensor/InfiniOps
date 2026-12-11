#pragma once

#include <infini/ops/runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace infini::ops::testing {

// Platform-neutral data and oracle. Consumers supply allocations, submissions
// and synchronization, and run the same fixtures through every tested entry.
struct AddDomainLayout {
  Tensor::Shape shape;
  Tensor::Strides strides;
};
struct AddDomainFixture {
  std::string name;
  AddDomainLayout input, other, output;
};
inline std::vector<AddDomainFixture> add_domain_fixtures(std::size_t width) {
  const AddDomainLayout dense{{2, width}, {static_cast<std::ptrdiff_t>(width), 1}};
  const AddDomainLayout padded{{2, width}, {static_cast<std::ptrdiff_t>(width + 3), 1}};
  const AddDomainLayout transposed{{2, width}, {1, 3}};
  const AddDomainLayout row{{width}, {1}};
  const AddDomainLayout volume{{2, 2, width},
                              {static_cast<std::ptrdiff_t>(2 * (width + 3) + 1),
                               static_cast<std::ptrdiff_t>(width + 3), 1}};
  const AddDomainLayout empty{{0, width}, {static_cast<std::ptrdiff_t>(width), 1}};
  return {{"dense", dense, dense, dense},
          {"padded", padded, padded, padded},
          {"transposed", transposed, transposed, transposed},
          {"row_broadcast", padded, row, padded},
          {"column_broadcast", {{2, 1}, {1, 1}}, row, padded},
          {"scalar_broadcast", {{}, {}}, padded, padded},
          {"rank3", volume, {{1, 1, width}, {static_cast<std::ptrdiff_t>(width),
                                          static_cast<std::ptrdiff_t>(width), 1}}, volume},
          {"empty", empty, row, empty},
          {"scalar", {{}, {}}, {{}, {}}, {{}, {}}}};
}
inline bool add_domain_same_layout(const AddDomainLayout &a, const AddDomainLayout &b) {
  return a.shape == b.shape && a.strides == b.strides;
}
inline std::size_t add_domain_count(const AddDomainLayout &layout) {
  std::size_t count = 1;
  for (auto size : layout.shape) count *= size;
  return count;
}
inline std::size_t add_domain_offset(std::size_t flat, const AddDomainLayout &input,
                                     const AddDomainLayout &output) {
  std::size_t offset = 0;
  for (std::size_t axis = output.shape.size(); axis-- > 0;) {
    const auto coordinate = flat % output.shape[axis];
    flat /= output.shape[axis];
    if (axis + input.shape.size() >= output.shape.size()) {
      const auto dim = axis + input.shape.size() - output.shape.size();
      if (input.shape[dim] != 1) offset += coordinate * input.strides[dim];
    }
  }
  return offset;
}
inline constexpr std::array<DataType, 12> add_domain_dtypes{
    DataType::kFloat16, DataType::kBFloat16, DataType::kFloat32, DataType::kFloat64,
    DataType::kInt8, DataType::kInt16, DataType::kInt32, DataType::kInt64,
    DataType::kUInt8, DataType::kUInt16, DataType::kUInt32, DataType::kUInt64};
inline bool add_domain_floating(DataType dtype) {
  return dtype == DataType::kFloat16 || dtype == DataType::kBFloat16 ||
         dtype == DataType::kFloat32 || dtype == DataType::kFloat64;
}
inline std::size_t add_domain_bytes(DataType dtype) {
  switch (dtype) {
  case DataType::kInt8: case DataType::kUInt8: return 1;
  case DataType::kFloat16: case DataType::kBFloat16:
  case DataType::kInt16: case DataType::kUInt16: return 2;
  case DataType::kFloat32: case DataType::kInt32: case DataType::kUInt32: return 4;
  case DataType::kFloat64: case DataType::kInt64: case DataType::kUInt64: return 8;
  default: throw std::invalid_argument("Add domain fixture dtype");
  }
}
template <class T> inline void add_domain_store(void *target, long double value) {
  const auto stored = static_cast<T>(value);
  std::memcpy(target, &stored, sizeof(T));
}
template <class T> inline long double add_domain_load(const void *source) {
  T stored; std::memcpy(&stored, source, sizeof(T)); return stored;
}
inline void add_domain_encode(void *target, long double value, DataType dtype) {
  switch (dtype) {
#define ADD_DOMAIN_STORE(code, type) case DataType::code: add_domain_store<type>(target, value); return
  ADD_DOMAIN_STORE(kInt8, std::int8_t); ADD_DOMAIN_STORE(kUInt8, std::uint8_t);
  ADD_DOMAIN_STORE(kInt16, std::int16_t); ADD_DOMAIN_STORE(kUInt16, std::uint16_t);
  ADD_DOMAIN_STORE(kInt32, std::int32_t); ADD_DOMAIN_STORE(kUInt32, std::uint32_t);
  ADD_DOMAIN_STORE(kInt64, std::int64_t); ADD_DOMAIN_STORE(kUInt64, std::uint64_t);
  ADD_DOMAIN_STORE(kFloat32, float); ADD_DOMAIN_STORE(kFloat64, double);
#undef ADD_DOMAIN_STORE
  case DataType::kFloat16: {
    const auto stored = infini::rt::Float16::FromFloat(static_cast<float>(value));
    std::memcpy(target, &stored, 2); return;
  }
  case DataType::kBFloat16: {
    const auto stored = infini::rt::BFloat16::FromFloat(static_cast<float>(value));
    std::memcpy(target, &stored, 2); return;
  }
  default: throw std::invalid_argument("Add domain encode dtype");
  }
}
inline long double add_domain_decode(const void *source, DataType dtype) {
  switch (dtype) {
#define ADD_DOMAIN_LOAD(code, type) case DataType::code: return add_domain_load<type>(source)
  ADD_DOMAIN_LOAD(kInt8, std::int8_t); ADD_DOMAIN_LOAD(kUInt8, std::uint8_t);
  ADD_DOMAIN_LOAD(kInt16, std::int16_t); ADD_DOMAIN_LOAD(kUInt16, std::uint16_t);
  ADD_DOMAIN_LOAD(kInt32, std::int32_t); ADD_DOMAIN_LOAD(kUInt32, std::uint32_t);
  ADD_DOMAIN_LOAD(kInt64, std::int64_t); ADD_DOMAIN_LOAD(kUInt64, std::uint64_t);
  ADD_DOMAIN_LOAD(kFloat32, float); ADD_DOMAIN_LOAD(kFloat64, double);
#undef ADD_DOMAIN_LOAD
  case DataType::kFloat16: {
    infini::rt::Float16 stored; std::memcpy(&stored, source, 2); return stored.ToFloat();
  }
  case DataType::kBFloat16: {
    infini::rt::BFloat16 stored; std::memcpy(&stored, source, 2); return stored.ToFloat();
  }
  default: throw std::invalid_argument("Add domain decode dtype");
  }
}
inline long double add_domain_value(std::size_t index, DataType dtype, bool other) {
  const auto small = static_cast<int>((index * (other ? 7 : 3)) % 13) - 6;
  if (add_domain_floating(dtype)) return small / 8.0L;
  const bool unsigned_value = dtype == DataType::kUInt8 || dtype == DataType::kUInt16 ||
                              dtype == DataType::kUInt32 || dtype == DataType::kUInt64;
  const long double base = add_domain_bytes(dtype) == 8 ? 35184372088832.L :
                           add_domain_bytes(dtype) == 4 ? 16777216.L : 0.L;
  return (unsigned_value ? small + 7 : small) + base;
}
inline bool add_domain_matches(long double actual, long double left, long double right,
                               double alpha, DataType dtype) {
  long double expected;
  if (add_domain_floating(dtype) && dtype != DataType::kFloat64)
    expected = static_cast<float>(left) + static_cast<float>(alpha) * static_cast<float>(right);
  else expected = left + alpha * right;
  if (std::isnan(expected)) return std::isnan(actual);
  if (std::isinf(expected)) return actual == expected;
  if (!std::isfinite(actual)) return false;
  const long double tolerance = dtype == DataType::kBFloat16 ? 0.01L :
                                dtype == DataType::kFloat16 ? 0.001L :
                                dtype == DataType::kFloat32 ? 1e-7L :
                                dtype == DataType::kFloat64 ? 1e-15L : 0.L;
  return std::abs(actual - expected) <= tolerance * std::max(1.L, std::abs(expected));
}

} // namespace infini::ops::testing
