#pragma once

#include <type_traits>

namespace infini::ops::detail {
template <class DType, class = void>
struct HasBoolDType : std::false_type {};

template <class DType>
struct HasBoolDType<DType, std::void_t<decltype(DType::kBool)>> : std::true_type {};

template <class DType>
constexpr bool is_boolean_dtype(DType dtype) {
  if constexpr (HasBoolDType<DType>::value)
    return dtype == DType::kBool;
  return false;
}
} // namespace infini::ops::detail
