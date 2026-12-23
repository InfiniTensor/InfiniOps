#pragma once
#include <infini/ops/runtime.h>
#include <type_traits>

namespace infini::ops {
// Keep the query usable with older RT headers that predate this device.
namespace detail {
template <class T, class = void> struct PagedLayout {
  static constexpr bool head_major(T) { return false; }
};
template <class T> struct PagedLayout<T, std::void_t<decltype(T::kKunlun)>> {
  static constexpr bool head_major(T type) { return type == T::kKunlun; }
};
} // namespace detail
inline constexpr bool PagedCacheHeadMajorLayoutOf(Device::Type type) {
  return detail::PagedLayout<Device::Type>::head_major(type);
}
template <Device::Type Type>
struct PagedCacheHeadMajorLayout : std::bool_constant<PagedCacheHeadMajorLayoutOf(Type)> {};
} // namespace infini::ops
