#pragma once

#include <infini/ops/runtime.h>
#include <infini/rt/cpu/data_type_.h>

#include <type_traits>

namespace infini::ops::cpu {
template <class T>
inline constexpr bool reduced_float =
    std::is_same_v<T, infini::rt::Float16> || std::is_same_v<T, infini::rt::BFloat16>;

// The pinned CPU conversions round through FP32 only for reduced floats.
template <class Out, class In>
Out numeric_cast(In value) {
  if constexpr (std::is_same_v<Out, In>) {
    return value;
  } else if constexpr (reduced_float<In>) {
    if constexpr (reduced_float<Out>)
      return Out::FromFloat(value.ToFloat());
    else
      return static_cast<Out>(value.ToFloat());
  } else if constexpr (reduced_float<Out>) {
    return Out::FromFloat(static_cast<float>(value));
  } else {
    return static_cast<Out>(value);
  }
}

template <DataType Type>
struct NumericType {
  using type = infini::rt::TypeMapType<Device::Type::kCpu, Type>;
};

template <class Invoke>
void visit_floating(DataType dtype, Invoke invoke) {
  switch (dtype) {
  case DataType::kFloat16: return invoke(NumericType<DataType::kFloat16>{});
  case DataType::kBFloat16: return invoke(NumericType<DataType::kBFloat16>{});
  case DataType::kFloat32: return invoke(NumericType<DataType::kFloat32>{});
  case DataType::kFloat64: return invoke(NumericType<DataType::kFloat64>{});
  default: throw std::invalid_argument("CPU operation requires a floating-point dtype");
  }
}

template <class Invoke>
void visit_numeric(DataType dtype, Invoke invoke) {
  switch (dtype) {
  case DataType::kInt8: return invoke(NumericType<DataType::kInt8>{});
  case DataType::kInt16: return invoke(NumericType<DataType::kInt16>{});
  case DataType::kInt32: return invoke(NumericType<DataType::kInt32>{});
  case DataType::kInt64: return invoke(NumericType<DataType::kInt64>{});
  case DataType::kUInt8: return invoke(NumericType<DataType::kUInt8>{});
  case DataType::kUInt16: return invoke(NumericType<DataType::kUInt16>{});
  case DataType::kUInt32: return invoke(NumericType<DataType::kUInt32>{});
  case DataType::kUInt64: return invoke(NumericType<DataType::kUInt64>{});
  case DataType::kFloat16: return invoke(NumericType<DataType::kFloat16>{});
  case DataType::kBFloat16: return invoke(NumericType<DataType::kBFloat16>{});
  case DataType::kFloat32: return invoke(NumericType<DataType::kFloat32>{});
  case DataType::kFloat64: return invoke(NumericType<DataType::kFloat64>{});
  default: break;
  }
  throw std::invalid_argument("CPU numeric conversion requires a supported float or integer dtype");
}

inline std::size_t strided_index(std::size_t index, std::size_t rank,
                                const std::size_t *shape, const std::ptrdiff_t *strides) {
  std::size_t offset = 0;
  for (std::size_t i = rank; i-- > 0;) {
    offset += (index % shape[i]) * strides[i];
    index /= shape[i];
  }
  return offset;
}
} // namespace infini::ops::cpu
